from typing import Optional, Tuple
import torch
import torch.nn as nn

class SiglipVisionConfig:

    def __init__(
        self,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_channels=3,
        image_size=224,
        patch_size=16,
        layer_norm_eps=1e-6,
        attention_dropout=0.0,
        num_image_tokens: int = None,
        **kwargs
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.image_size = image_size
        self.attention_dropout = attention_dropout
        self.layer_norm_eps = layer_norm_eps
        self.num_image_tokens = num_image_tokens


class SiglipVisionEmbedding(nn.Module):
    def __init__(self, config=SiglipVisionConfig ):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_embed = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding='valid'
        )

        self.num_patches = (self.image_size // self.patch_size)**2
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(self.num_positions , self.embed_dim)    # This creates a lookup table for embeddings
        self.register_buffer(
            "position_ids",
            torch.arange(self.num_positions).expand(-1 , 1),
            persistent=False
        )

    def forward(self , pixel_value : torch.FloatTensor) -> torch.Tensor:
        _,_,height,width = pixel_value.shape      # [Batch_Size , Channels , Height , Width]

        patch_embeds = self.patch_embed(pixel_value)  # [Batch_Size , Embed_dim , Num_patches]  , where Num_patches = N_patches_Height * N_patches_Width

        embeddings = patch_embeds.flatten(2)

        embeddings = embeddings.transpose(1,2)  # [Batch_Size , Embed_dim , Num_patches]  -> [Batch_Size , Num_patches, Embed_dim ]   , we made num_patches to come before embed_dim because as input to transformer we need to give sequence of embeddings

        embeddings = embeddings + self.position_embedding(self.position_ids)   # [Batch_size , Num_patches , Embed_dim]

        return embeddings
    

class SiglipAttention(nn.Module):
    def __init__(self, config=SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_head = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_head
        self.scale = self.head_dim ** -0.5    # equivalent to 1 / sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.embed_dim , self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim , self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim , self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim , self.embed_dim)


    def forward(self , hidden_state : torch.Tensor) -> Tuple[torch.Tensor , Optional[torch.Tensor]]:

        batch_size , seq_len , _ = hidden_state.size()    # [Batch_Size , Num_Patches , Embed_Dim]

        query_state = self.q_proj(hidden_state)

        key_state = self.k_proj(hidden_state)

        value_state = self.v_proj(hidden_state)

        # [Batch_Size , Num_Patches , Num_Head , Head_Dim]    Embed Dim here got converted into number of head * each head dimension 
        query_state = query_state.view(batch_size , seq_len , self.num_head , self.head_dim).transpose(1 , 2)
        key_state = key_state.view(batch_size , seq_len , self.num_head , self.head_dim).transpose(1 , 2)
        value_state = value_state.view(batch_size , seq_len , self.num_head , self.head_dim).transpose(1 , 2)

         # Calculate the attention using the formula Q * K^T / sqrt(d_k). attn_weights: [Batch_Size, Num_Heads, Num_Patches, Num_Patches]
        attn_weights = (torch.matmul(query_state, key_state.transpose(2, 3)) * self.scale)
        
        if attn_weights.size() != (batch_size, self.num_heads, seq_len, seq_len):
            raise ValueError(
                f"Attention weights should be of size {(batch_size, self.num_heads, seq_len, seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        # Apply the softmax row-wise. attn_weights: [Batch_Size, Num_Heads, Num_Patches, Num_Patches]
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_state.dtype)
        # Apply dropout only during training
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        # Multiply the attention weights by the value states. attn_output: [Batch_Size, Num_Heads, Num_Patches, Head_Dim]
        attn_output = torch.matmul(attn_weights, value_state)

        if attn_output.size() != (batch_size, self.num_heads, seq_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(batch_size, self.num_heads, seq_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )
        # [Batch_Size, Num_Heads, Num_Patches, Head_Dim] -> [Batch_Size, Num_Patches, Num_Heads, Head_Dim]
        attn_output = attn_output.transpose(1, 2).contiguous()
        # [Batch_Size, Num_Patches, Num_Heads, Head_Dim] -> [Batch_Size, Num_Patches, Embed_Dim]
        attn_output = attn_output.reshape(batch_size, seq_len, self.embed_dim)
        # [Batch_Size, Num_Patches, Embed_Dim]
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights
        

        

class SiglipMLP(nn.Module):
    def __init__(self, config=SiglipVisionConfig):
        super().__init__()
        self.config=config
        self.fc1 = nn.Linear(config.hidden_size , config.intermediate_size) 
        self.fc2 = nn.Linear(config.intermediate_size , config.hidden_size) 

    def forward(self, hidden_states : torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)   # [Batch_Size , Num_patches , Intermediate_size]

        hidden_states = nn.functional.gelu(hidden_states)

        hidden_states = self.fc2(hidden_states)  # [Batch_size , Num_patches , Embed_dim]

        return hidden_states


class SiglipEncoderLayer(nn.Module):
    def __init__(self, config=SiglipVisionConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = SiglipAttention(config)
        self.layer_norm1 = nn.LayerNorm(self.embed_dim , eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim , eps=config.layer_norm_eps)

    def forward(self , hidden_state):
        residual = hidden_state   # [Batch_Size , Num_Patches , Embed_dim]

        hidden_state = self.layer_norm1(hidden_state)  # [Batch_Size , Num_Patches , Embed_dim]

        hidden_state , _ = self.self_attn(hidden_state)   # It also does not change shape of input tensor but certainly just gives you contexualized embedding

        hidden_state = residual + hidden_state   # We introduced residual connection

        residual = hidden_state  # Saving another skip connection

        hidden_state = self.layer_norm2(hidden_state)

        hidden_state = self.mlp(hidden_state)

        hidden_state = residual + hidden_state

        return hidden_state
        


class SiglipVisionTransformer(nn.Module):
    def __init__(self , config=SiglipVisionConfig):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size

        self.embedding = SiglipVisionEmbedding(config)
        self.encoder = SiglipAttention(config)
        self.post_normalization = nn.LayerNorm(embed_dim , eps=config.layer_norm_eps)

    def forward(self , pixel_value):
        hidden_state = self.embedding(pixel_value)
        final_state = self.encoder(input_embeds=hidden_state)
        final_state = self.post_normalization(final_state)
        return final_state


class SiglipVisionModel(nn.Module):
    def __init__(self, config : SiglipVisionConfig ):
        super().__init__()
        self.config = config
        self.vision_model = SiglipVisionTransformer(config)
        
    def forward(self , pixel_value) -> Tuple:
        # [Batch_Size , Channel , Width , Height]  -->  [Batch_Size , Num_Patches , Embed_Dimension]
        return self.vision_model(pixel_value=pixel_value)
        
