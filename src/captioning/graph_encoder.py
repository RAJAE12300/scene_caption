"""
Graph Encoder pour Scene Graphs avec Transformer
Encode les objets et relations en représentations vectorielles
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Optional


class PositionalEncoding(nn.Module):
    """Positional encoding pour Transformer"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 200):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch. exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x:  Tensor (seq_len, batch_size, d_model)
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class GraphTransformerEncoder(nn.Module):
    """
    Transformer Encoder pour Scene Graphs
    
    Encode: 
    - Object features (visual)
    - Object labels (semantic)
    - Relations (edges)
    - Spatial positions (boxes)
    """
    
    def __init__(
        self,
        visual_dim: int = 1024,
        obj_vocab_size: int = 15000,
        rel_vocab_size: int = 6000,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward:  int = 2048,
        dropout: float = 0.1,
        max_objects: int = 100,
    ):
        super().__init__()
        
        self. d_model = d_model
        self.max_objects = max_objects
        
        # Projections
        self.visual_proj = nn.Linear(visual_dim, d_model)
        self.obj_embedding = nn.Embedding(obj_vocab_size, d_model)
        self.rel_embedding = nn.Embedding(rel_vocab_size, d_model)
        
        # Spatial encoding (boxes → features)
        self.box_encoder = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, d_model)
        )
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=max_objects)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=False  # (seq, batch, feature)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Graph-level aggregation
        self.graph_pooling = nn.Linear(d_model, d_model)
        
    def forward(
        self,
        obj_feats: torch.Tensor,      # (batch, N_objects, visual_dim)
        obj_labels: torch.Tensor,     # (batch, N_objects)
        boxes: torch.Tensor,          # (batch, N_objects, 4)
        relations: Optional[List[List[tuple]]] = None,  # List of (subj_idx, rel_idx, obj_idx)
        padding_mask: Optional[torch.Tensor] = None  # (batch, N_objects)
    ):
        """
        Args:
            obj_feats: Visual features des objets
            obj_labels:  Indices des labels objets
            boxes: Bounding boxes normalisées [x1, y1, x2, y2]
            relations: Liste de triplets (sujet, relation, objet)
            padding_mask: Mask pour objets paddés (True = ignoré)
        
        Returns:
            encoder_output: (N_objects, batch, d_model)
            graph_embedding: (batch, d_model)
        """
        batch_size, num_objects, _ = obj_feats.size()
        
        # 1. Combiner visual + semantic + spatial
        visual_emb = self.visual_proj(obj_feats)  # (batch, N, d_model)
        semantic_emb = self.obj_embedding(obj_labels)  # (batch, N, d_model)
        spatial_emb = self.box_encoder(boxes)  # (batch, N, d_model)
        
        # Fusion (simple somme, peut être amélioré)
        node_features = visual_emb + semantic_emb + spatial_emb  # (batch, N, d_model)
        
        # 2. Ajouter relation features (si disponibles)
        if relations is not None:
            node_features = self._add_relation_features(node_features, relations)
        
        # 3. Transpose pour Transformer:  (N, batch, d_model)
        node_features = node_features.transpose(0, 1)
        
        # 4. Positional encoding
        node_features = self.pos_encoder(node_features)
        
        # 5. Transformer encoding
        # src_key_padding_mask: (batch, N) - True pour positions à ignorer
        encoder_output = self.transformer_encoder(
            node_features,
            src_key_padding_mask=padding_mask
        )  # (N, batch, d_model)
        
        # 6. Layer norm
        encoder_output = self.layer_norm(encoder_output)
        
        # 7. Graph-level pooling (mean pooling sur objets)
        if padding_mask is not None:
            # Masquer objets paddés
            mask = (~padding_mask).unsqueeze(-1).transpose(0, 1)  # (N, batch, 1)
            masked_output = encoder_output * mask
            graph_embedding = masked_output.sum(dim=0) / mask.sum(dim=0).clamp(min=1)
        else:
            graph_embedding = encoder_output. mean(dim=0)  # (batch, d_model)
        
        graph_embedding = self.graph_pooling(graph_embedding)
        graph_embedding = torch.tanh(graph_embedding)
        
        return encoder_output, graph_embedding
    
    def _add_relation_features(self, node_features, relations):
        """
        Ajoute les features de relations aux nodes
        
        Args:
            node_features: (batch, N_objects, d_model)
            relations: List[List[tuple]] - (subj_idx, rel_idx, obj_idx) pour chaque batch
        
        Returns:
            node_features avec relations ajoutées
        """
        batch_size, num_objects, d_model = node_features.size()
        device = node_features.device
        
        # Créer matrice d'adjacence pondérée par relations
        relation_features = torch.zeros_like(node_features)
        
        for b, batch_relations in enumerate(relations):
            if batch_relations is None or len(batch_relations) == 0:
                continue
            
            for subj_idx, rel_idx, obj_idx in batch_relations: 
                if subj_idx >= num_objects or obj_idx >= num_objects: 
                    continue
                
                # Relation embedding
                rel_emb = self.rel_embedding(torch.tensor(rel_idx, device=device))
                
                # Ajouter au sujet (outgoing edge)
                relation_features[b, subj_idx] += rel_emb * 0.5
                
                # Ajouter à l'objet (incoming edge)
                relation_features[b, obj_idx] += rel_emb * 0.5
        
        return node_features + relation_features


class CaptionTransformerDecoder(nn.Module):
    """
    Transformer Decoder pour génération de captions
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        nhead:  int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_caption_len: int = 50,
    ):
        super().__init__()
        
        self. d_model = d_model
        self.max_caption_len = max_caption_len
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=max_caption_len)
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=False
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Linear(d_model, vocab_size)
        
        # Layer norm
        self. layer_norm = nn.LayerNorm(d_model)
        
    def forward(
        self,
        tgt_tokens: torch.Tensor,           # (batch, tgt_len)
        memory: torch.Tensor,               # (src_len, batch, d_model) - from encoder
        tgt_mask:  Optional[torch.Tensor] = None,
        tgt_key_padding_mask:  Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch. Tensor] = None,
    ):
        """
        Args: 
            tgt_tokens: Target tokens (captions)
            memory:  Encoder output (graph features)
            tgt_mask:  Causal mask pour autoregressive
            tgt_key_padding_mask: Mask pour padding tokens
            memory_key_padding_mask:  Mask pour encoder padding
        
        Returns:
            logits: (batch, tgt_len, vocab_size)
        """
        # Token embedding
        tgt_emb = self.token_embedding(tgt_tokens) * math.sqrt(self.d_model)
        
        # Transpose:  (tgt_len, batch, d_model)
        tgt_emb = tgt_emb. transpose(0, 1)
        
        # Positional encoding
        tgt_emb = self.pos_encoder(tgt_emb)
        
        # Decoder
        output = self.transformer_decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )  # (tgt_len, batch, d_model)
        
        # Layer norm
        output = self.layer_norm(output)
        
        # Transpose back: (batch, tgt_len, d_model)
        output = output.transpose(0, 1)
        
        # Project to vocabulary
        logits = self.output_proj(output)  # (batch, tgt_len, vocab_size)
        
        return logits
    
    def generate_square_subsequent_mask(self, sz:  int) -> torch.Tensor:
        """Génère causal mask pour autoregressive generation"""
        mask = torch.triu(torch. ones(sz, sz), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask


class SceneGraphCaptioner(nn. Module):
    """
    Model complet:  Scene Graph → Caption
    """
    
    def __init__(
        self,
        visual_dim: int = 1024,
        obj_vocab_size: int = 15000,
        rel_vocab_size: int = 6000,
        caption_vocab_size: int = 10000,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers:  int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_objects: int = 100,
        max_caption_len:  int = 50,
    ):
        super().__init__()
        
        self.encoder = GraphTransformerEncoder(
            visual_dim=visual_dim,
            obj_vocab_size=obj_vocab_size,
            rel_vocab_size=rel_vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_objects=max_objects,
        )
        
        self. decoder = CaptionTransformerDecoder(
            vocab_size=caption_vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_caption_len=max_caption_len,
        )
        
        self. d_model = d_model
        self.max_caption_len = max_caption_len
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights (important pour Transformer!)"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self,
        obj_feats: torch.Tensor,
        obj_labels: torch. Tensor,
        boxes: torch. Tensor,
        tgt_tokens: torch.Tensor,
        relations: Optional[List[List[tuple]]] = None,
        obj_padding_mask: Optional[torch. Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None,
    ):
        """
        Training forward pass
        
        Args: 
            obj_feats: (batch, N_objects, visual_dim)
            obj_labels:  (batch, N_objects)
            boxes: (batch, N_objects, 4)
            tgt_tokens: (batch, caption_len) - ground truth captions
            relations: List of (subj, rel, obj) tuples
            obj_padding_mask: (batch, N_objects)
            tgt_padding_mask: (batch, caption_len)
        
        Returns:
            logits: (batch, caption_len, vocab_size)
        """
        # Encode scene graph
        memory, graph_emb = self.encoder(
            obj_feats=obj_feats,
            obj_labels=obj_labels,
            boxes=boxes,
            relations=relations,
            padding_mask=obj_padding_mask
        )  # memory: (N_objects, batch, d_model)
        
        # Generate causal mask for decoder
        tgt_len = tgt_tokens.size(1)
        tgt_mask = self.decoder.generate_square_subsequent_mask(tgt_len).to(tgt_tokens.device)
        
        # Decode caption
        logits = self.decoder(
            tgt_tokens=tgt_tokens,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=obj_padding_mask
        )  # (batch, caption_len, vocab_size)
        
        return logits
    
    @torch.no_grad()
    def generate(
        self,
        obj_feats: torch.Tensor,
        obj_labels: torch. Tensor,
        boxes: torch.Tensor,
        relations: Optional[List[List[tuple]]] = None,
        obj_padding_mask: Optional[torch. Tensor] = None,
        start_token_id: int = 1,  # <BOS>
        end_token_id: int = 2,    # <EOS>
        max_len: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ):
        """
        Génération autoregressive (inference)
        
        Args: 
            obj_feats, obj_labels, boxes:  Scene graph
            start_token_id:  ID du token <BOS>
            end_token_id: ID du token <EOS>
            max_len: Longueur max du caption
            temperature: Temperature pour sampling
            top_k: Top-k sampling
            top_p:  Nucleus sampling
        
        Returns: 
            generated_tokens: (batch, generated_len)
        """
        self.eval()
        batch_size = obj_feats. size(0)
        device = obj_feats.device
        
        # Encode scene graph
        memory, graph_emb = self.encoder(
            obj_feats=obj_feats,
            obj_labels=obj_labels,
            boxes=boxes,
            relations=relations,
            padding_mask=obj_padding_mask
        )
        
        # Start with <BOS> token
        generated = torch.full((batch_size, 1), start_token_id, dtype=torch.long, device=device)
        
        # Flags pour savoir quelles séquences sont terminées
        finished = torch. zeros(batch_size, dtype=torch.bool, device=device)
        
        for step in range(max_len - 1):
            # Generate causal mask
            tgt_mask = self.decoder.generate_square_subsequent_mask(generated.size(1)).to(device)
            
            # Decode
            logits = self.decoder(
                tgt_tokens=generated,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=obj_padding_mask
            )  # (batch, current_len, vocab_size)
            
            # Get logits for last position
            next_token_logits = logits[:, -1, : ] / temperature  # (batch, vocab_size)
            
            # Sampling
            if top_k is not None: 
                next_token_logits = self._top_k_filtering(next_token_logits, top_k)
            if top_p is not None: 
                next_token_logits = self._top_p_filtering(next_token_logits, top_p)
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (batch, 1)
            
            # Append to generated
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check if <EOS> generated
            finished = finished | (next_token. squeeze(1) == end_token_id)
            
            # Stop if all sequences finished
            if finished.all():
                break
        
        return generated
    
    def _top_k_filtering(self, logits, top_k):
        """Top-k filtering"""
        values, _ = torch.topk(logits, top_k)
        min_values = values[:, -1]. unsqueeze(1)
        return torch.where(logits < min_values, torch.full_like(logits, float('-inf')), logits)
    
    def _top_p_filtering(self, logits, top_p):
        """Nucleus (top-p) filtering"""
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        
        # Remove tokens with cumulative probability above threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = 0
        
        for i in range(logits.size(0)):
            indices_to_remove = sorted_indices[i, sorted_indices_to_remove[i]]
            logits[i, indices_to_remove] = float('-inf')
        
        return logits