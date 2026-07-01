"""
Training script pour Scene Graph Captioning Transformer
Optimisé avec gestion mémoire et stabilité
Version finale avec toutes les optimisations
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import json
import time
from tqdm import tqdm
import numpy as np

from src.captioning.graph_encoder import SceneGraphCaptioner
from src.captioning.caption_dataset import VGCaptionDataset, collate_fn
from src. captioning.build_vocab import VocabularyBuilder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "caption_model"
VOCAB_PATH = PROJECT_ROOT / "data" / "processed" / "caption_vocab.json"


class CaptionTrainer: 
    """Trainer pour Caption Model avec gestion mémoire optimisée"""
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        vocab,
        device,
        learning_rate=1e-4,
        weight_decay=1e-5,
        checkpoint_dir=CHECKPOINT_DIR,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.vocab = vocab
        self.device = device
        self. checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        # Learning rate scheduler (warmup + cosine decay)
        self.num_training_steps = len(train_loader) * 20  # 20 epochs
        self.warmup_steps = len(train_loader) * 2  # 2 epochs warmup
        self.scheduler = self._get_scheduler()
        
        # Loss
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=vocab.pad_idx,
            label_smoothing=0.1
        )
        
        # Metrics
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        
    def _get_scheduler(self):
        """Warmup + Cosine decay scheduler"""
        def lr_lambda(current_step):
            if current_step < self.warmup_steps:
                return float(current_step) / float(max(1, self.warmup_steps))
            progress = float(current_step - self.warmup_steps) / float(max(1, self.num_training_steps - self.warmup_steps))
            return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
        
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def train_epoch(self, epoch):
     self.model.train()
     total_loss = 0

     pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]")

     for batch_idx, batch in enumerate(pbar):
        try:
            # Zero gradients
            self.optimizer.zero_grad()

            # Move to device
            obj_feats = batch['obj_feats'].to(self.device, non_blocking=True)
            obj_labels = batch['obj_labels'].to(self.device, non_blocking=True)
            boxes = batch['boxes'].to(self.device, non_blocking=True)
            caption_tokens = batch['caption_tokens'].to(self.device, non_blocking=True)
            obj_padding_mask = batch['obj_padding_mask'].to(self.device, non_blocking=True)
            caption_padding_mask = batch['caption_padding_mask'].to(self.device, non_blocking=True)
            relations = batch['relations']

            # Forward
            input_tokens = caption_tokens[:, :-1]
            target_tokens = caption_tokens[:, 1:]

            logits = self.model(
                obj_feats=obj_feats,
                obj_labels=obj_labels,
                boxes=boxes,
                tgt_tokens=input_tokens,
                relations=relations,
                obj_padding_mask=obj_padding_mask,
                tgt_padding_mask=caption_padding_mask[:, :-1]
            )

            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                target_tokens.reshape(-1)
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()

            # 💡 Détacher tout, valeurs pures, pas de gradient
            loss_value = loss.detach().item()
            total_loss += loss_value

            # -----------------------------------------
            # 🔥 Libère explicitement TOUTES les vars tensor et torch
            del obj_feats, obj_labels, boxes, caption_tokens
            del obj_padding_mask, caption_padding_mask
            del input_tokens, target_tokens, logits, loss

            # 🔥 Force un garbage collect régulier pour éviter fuite mémoire Python
            import gc
            if batch_idx % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            # -----------------------------------------

            # Affichage
            avg_loss = total_loss / (batch_idx + 1)
            pbar.set_postfix({
                'loss': f'{loss_value:.4f}',
                'avg_loss': f'{avg_loss:.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.6f}'
            })

        except RuntimeError as e:
            print(f"\n[Batch {batch_idx}] RuntimeError: {e}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

     return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate(self, epoch):
        """
        Validation avec gestion mémoire
        
        torch.no_grad() désactive le tracking des gradients
        → Économise mémoire et accélère
        """
        self.model. eval()
        total_loss = 0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]  ")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            obj_feats = batch['obj_feats'].to(self.device, non_blocking=True)
            obj_labels = batch['obj_labels'].to(self.device, non_blocking=True)
            boxes = batch['boxes'].to(self.device, non_blocking=True)
            caption_tokens = batch['caption_tokens'].to(self.device, non_blocking=True)
            obj_padding_mask = batch['obj_padding_mask'].to(self.device, non_blocking=True)
            caption_padding_mask = batch['caption_padding_mask'].to(self.device, non_blocking=True)
            relations = batch['relations']
            
            # Forward pass
            input_tokens = caption_tokens[:, :-1]
            target_tokens = caption_tokens[:, 1:]
            
            logits = self.model(
                obj_feats=obj_feats,
                obj_labels=obj_labels,
                boxes=boxes,
                tgt_tokens=input_tokens,
                relations=relations,
                obj_padding_mask=obj_padding_mask,
                tgt_padding_mask=caption_padding_mask[:, :-1]
            )
            
            # Compute loss
            loss = self.criterion(
                logits. reshape(-1, logits.size(-1)),
                target_tokens.reshape(-1)
            )
            
            # Record loss
            loss_value = loss.item()
            total_loss += loss_value
            
            # Libérer mémoire
            del obj_feats, obj_labels, boxes, caption_tokens
            del obj_padding_mask, caption_padding_mask
            del input_tokens, target_tokens
            del logits, loss
            
            # Update progress
            pbar.set_postfix({'loss': f'{loss_value:.4f}'})
        
        return total_loss / len(self.val_loader)
    
    @torch.no_grad()
    def generate_samples(self, num_samples=5):
        """Generate sample captions pour visualiser progression"""
        self.model.eval()
        
        print(f"\n{'='*80}")
        print(f"🎨 Sample Generations")
        print(f"{'='*80}\n")
        
        sample_count = 0
        for batch in self.val_loader:
            if sample_count >= num_samples: 
                break
            
            # Take first sample from batch
            obj_feats = batch['obj_feats'][:1].to(self.device)
            obj_labels = batch['obj_labels'][:1]. to(self.device)
            boxes = batch['boxes'][:1].to(self.device)
            obj_padding_mask = batch['obj_padding_mask'][:1]. to(self.device)
            relations = [batch['relations'][0]]
            gt_caption = batch['caption_text'][0]
            image_id = batch['image_id'][0]
            
            # Generate caption
            try:
                generated_tokens = self.model.generate(
                    obj_feats=obj_feats,
                    obj_labels=obj_labels,
                    boxes=boxes,
                    relations=relations,
                    obj_padding_mask=obj_padding_mask,
                    start_token_id=self.vocab.bos_idx,
                    end_token_id=self.vocab.eos_idx,
                    max_len=30,
                    temperature=0.7,
                    top_p=0.9
                )
                
                generated_caption = self.vocab.decode(generated_tokens[0]. cpu().tolist())
                
                print(f"Image ID: {image_id}")
                print(f"Ground Truth: {gt_caption}")
                print(f"Generated:     {generated_caption}")
                print(f"-" * 80 + "\n")
                
                sample_count += 1
                
            except Exception as e: 
                print(f"⚠️  Generation failed for image {image_id}: {e}")
                continue
            
            # Libérer mémoire
            del obj_feats, obj_labels, boxes, obj_padding_mask
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self. optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'train_losses': self.train_losses,
            'val_losses':  self.val_losses,
            'best_val_loss': self.best_val_loss,
        }
        
        # Save epoch checkpoint
        path = self.checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pth"
        torch.save(checkpoint, path)
        print(f"💾 Checkpoint sauvegardé: {path}")
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"🏆 Meilleur modèle sauvegardé:  {best_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """Charge checkpoint pour reprendre training"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.train_losses = checkpoint. get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        start_epoch = checkpoint['epoch'] + 1
        print(f"✅ Checkpoint chargé, reprise depuis epoch {start_epoch}")
        return start_epoch
    
    def train(self, num_epochs, start_epoch=0):
        """
        Train for num_epochs
        
        Args:
            num_epochs:  Nombre total d'epochs
            start_epoch: Epoch de départ (pour resume)
        """
        print(f"\n{'='*80}")
        print(f"🚀 TRAINING START")
        print(f"{'='*80}")
        print(f"Device: {self.device}")
        print(f"Epochs: {start_epoch+1} → {num_epochs}")
        print(f"Train samples: {len(self.train_loader. dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Total batches/epoch: {len(self.train_loader)}")
        print(f"{'='*80}\n")
        
        for epoch in range(start_epoch, num_epochs):
            epoch_start = time.time()
            
            # Train epoch
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate(epoch)
            self.val_losses.append(val_loss)
            
            epoch_time = time.time() - epoch_start
            
            # Print stats
            print(f"\n{'='*80}")
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:    {val_loss:.4f}")
            print(f"  Time: {epoch_time:.1f}s")
            print(f"  LR: {self.scheduler.get_last_lr()[0]:.6f}")
            
            # Generate samples périodiquement
            if (epoch + 1) % 2 == 0:  # Every 2 epochs
                self. generate_samples(num_samples=3)
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self. best_val_loss = val_loss
                print(f"  🎉 New best val loss: {val_loss:.4f}")
            
            self. save_checkpoint(epoch, val_loss, is_best=is_best)
            print(f"{'='*80}\n")
            
            # Nettoyer cache après chaque epoch
            torch.cuda. empty_cache()
        
        print(f"\n{'='*80}")
        print(f"✅ TRAINING COMPLETE!")
        print(f"{'='*80}")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        print(f"Final Train Loss: {self.train_losses[-1]:.4f}")
        print(f"Final Val Loss:  {self.val_losses[-1]:.4f}")
        print(f"{'='*80}\n")


def main():
    """Main training script"""
    
    # ========== CONFIG ==========
    BATCH_SIZE = 32
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-4
    D_MODEL = 512
    NHEAD = 8
    NUM_ENCODER_LAYERS = 6
    NUM_DECODER_LAYERS = 6
    MAX_OBJECTS = 50
    MAX_CAPTION_LEN = 30
    
    # Resume from checkpoint (optionnel)
    RESUME_FROM = None  # Ou path vers checkpoint
    # RESUME_FROM = CHECKPOINT_DIR / "checkpoint_epoch_1.pth"
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🔧 Device: {device}")
    
    if device. type == 'cuda':
        print(f"   GPU:  {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # ========== VOCABULARY ==========
    print(f"\n📚 Loading vocabulary...")
    vocab = VocabularyBuilder. load(VOCAB_PATH)
    print(f"✅ Vocabulaire chargé: {len(vocab)} tokens")
    print(f"   Vocab size: {len(vocab)}")
    
    # Load VG vocabularies
    obj_vocab = json.load(open(VG_DIR / "vg_object_vocab.json"))
    rel_vocab = json.load(open(VG_DIR / "vg_predicate_vocab.json"))
    
    # ========== DATASETS ==========
    print(f"\n📊 Creating datasets...")
    train_dataset = VGCaptionDataset(
        vg_dir=VG_DIR,
        vocabulary=vocab,
        split='train',
        max_objects=MAX_OBJECTS,
        max_caption_len=MAX_CAPTION_LEN,
        train_ratio=0.95
    )
    
    val_dataset = VGCaptionDataset(
        vg_dir=VG_DIR,
        vocabulary=vocab,
        split='val',
        max_objects=MAX_OBJECTS,
        max_caption_len=MAX_CAPTION_LEN,
        train_ratio=0.95
    )
    
    # ========== DATALOADERS ==========
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,  # Augmenté à 4 pour vitesse optimale
        collate_fn=collate_fn,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True  # Garde workers actifs entre epochs
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True
    )
    
    # ========== MODEL ==========
    print(f"\n🧠 Creating model...")
    model = SceneGraphCaptioner(
        visual_dim=1024,
        obj_vocab_size=len(obj_vocab),
        rel_vocab_size=len(rel_vocab),
        caption_vocab_size=len(vocab),
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=D_MODEL * 4,
        dropout=0.1,
        max_objects=MAX_OBJECTS,
        max_caption_len=MAX_CAPTION_LEN,
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {num_params:,}")
    
    # ========== TRAINER ==========
    trainer = CaptionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        vocab=vocab,
        device=device,
        learning_rate=LEARNING_RATE,
    )
    
    # ========== RESUME (optionnel) ==========
    start_epoch = 0
    if RESUME_FROM and Path(RESUME_FROM).exists():
        print(f"\n📥 Loading checkpoint:  {RESUME_FROM}")
        start_epoch = trainer.load_checkpoint(RESUME_FROM)
    
    # ========== TRAIN ==========
    try:
        trainer.train(num_epochs=NUM_EPOCHS, start_epoch=start_epoch)
    except KeyboardInterrupt: 
        print(f"\n\n⚠️  Training interrompu par l'utilisateur")
        print(f"💾 Sauvegarde checkpoint d'urgence...")
        trainer.save_checkpoint(
            epoch=len(trainer.train_losses) - 1,
            val_loss=trainer.val_losses[-1] if trainer.val_losses else float('inf'),
            is_best=False
        )
        print(f"✅ Checkpoint sauvegardé")
    except Exception as e:
        print(f"\n\n❌ Erreur pendant training: {e}")
        raise


if __name__ == "__main__":
    main()