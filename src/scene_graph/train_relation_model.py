import torch
import torch.nn as nn
import torch.optim as optim
from torch. utils.data import DataLoader, random_split
from pathlib import Path
import json
from tqdm import tqdm
import time

from src.scene_graph.vg_dataset import VGRelationDataset
from src.scene_graph.relation_model import RelationModel, RelationModelConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "relation_model"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collate_fn(batch):
    """
    Collate function pour créer un vrai batch compatible avec RelationModel.
    
    RelationModel attend: 
        - obj_feats: (B, N, D)
        - obj_labels: (B, N)
        - boxes: (B, N, 4)
        - pair_indices:  (B, P, 2)
        - rel_labels: (B, P)
    
    Ici on va padder pour avoir la même N et P dans tout le batch.
    """
    # Trouver max N et max P
    max_objs = max(s["obj_feats"].size(0) for s in batch)
    max_pairs = max(s["pair_indices"].size(0) for s in batch)
    
    B = len(batch)
    D = batch[0]["obj_feats"]. size(1)  # dimension features
    
    # Tenseurs paddés
    obj_feats_batch = torch.zeros(B, max_objs, D)
    obj_labels_batch = torch.zeros(B, max_objs, dtype=torch.long)
    boxes_batch = torch.zeros(B, max_objs, 4)
    pair_indices_batch = torch.zeros(B, max_pairs, 2, dtype=torch.long)
    rel_labels_batch = torch. zeros(B, max_pairs, dtype=torch.long)
    pair_mask_batch = torch.zeros(B, max_pairs, dtype=torch.bool)
    
    for i, sample in enumerate(batch):
        n = sample["obj_feats"]. size(0)
        p = sample["pair_indices"].size(0)
        
        obj_feats_batch[i, :n] = sample["obj_feats"]
        obj_labels_batch[i, :n] = sample["obj_labels"]
        boxes_batch[i, : n] = sample["boxes"]
        
        if p > 0:
            pair_indices_batch[i, :p] = sample["pair_indices"]
            rel_labels_batch[i, : p] = sample["rel_labels"]
            pair_mask_batch[i, :p] = True  # paires valides
    
    return {
        "obj_feats":  obj_feats_batch,
        "obj_labels": obj_labels_batch,
        "boxes": boxes_batch,
        "pair_indices": pair_indices_batch,
        "rel_labels": rel_labels_batch,
        "pair_mask": pair_mask_batch,
    }


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Entraîne le modèle pour une epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch in pbar:
        # Déplacer sur GPU/CPU
        obj_feats = batch["obj_feats"].to(device)
        obj_labels = batch["obj_labels"].to(device)
        boxes = batch["boxes"].to(device)
        pair_indices = batch["pair_indices"].to(device)
        rel_labels = batch["rel_labels"].to(device)
        pair_mask = batch["pair_mask"].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(obj_feats, obj_labels, boxes, pair_indices, pair_mask)  # (B, P, num_predicates)
        
        # Flatten pour le loss
        B, P, C = logits.shape
        logits_flat = logits.view(B * P, C)
        rel_labels_flat = rel_labels.view(B * P)
        pair_mask_flat = pair_mask.view(B * P)
        
        # Calculer loss seulement sur les paires valides
        loss = criterion(logits_flat[pair_mask_flat], rel_labels_flat[pair_mask_flat])
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistiques
        total_loss += loss.item()
        _, predicted = torch.max(logits_flat[pair_mask_flat], 1)
        correct += (predicted == rel_labels_flat[pair_mask_flat]).sum().item()
        total += pair_mask_flat.sum().item()
        
        # Mise à jour de la barre de progression
        pbar. set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100.0 * correct / total:.2f}%"
        })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """Évalue le modèle sur le val set"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            obj_feats = batch["obj_feats"].to(device)
            obj_labels = batch["obj_labels"].to(device)
            boxes = batch["boxes"].to(device)
            pair_indices = batch["pair_indices"].to(device)
            rel_labels = batch["rel_labels"].to(device)
            pair_mask = batch["pair_mask"].to(device)
            
            logits = model(obj_feats, obj_labels, boxes, pair_indices, pair_mask)
            
            # Flatten
            B, P, C = logits.shape
            logits_flat = logits.view(B * P, C)
            rel_labels_flat = rel_labels.view(B * P)
            pair_mask_flat = pair_mask.view(B * P)
            
            loss = criterion(logits_flat[pair_mask_flat], rel_labels_flat[pair_mask_flat])
            
            total_loss += loss.item()
            _, predicted = torch.max(logits_flat[pair_mask_flat], 1)
            correct += (predicted == rel_labels_flat[pair_mask_flat]).sum().item()
            total += pair_mask_flat.sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


def main():
    # ==================== Hyperparamètres ====================
    BATCH_SIZE = 16  # Réduit pour éviter OOM avec le padding
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    VAL_SPLIT = 0.1  # 10% pour validation
    
    FEAT_DIM = 1024
    HIDDEN_DIM = 512
    
    # ==================== Device ====================
    device = torch. device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🔧 Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU:   {torch.cuda.get_device_name(0)}")
    
    # ==================== Charger vocabulaires ====================
    print("\n📚 Chargement des vocabulaires...")
    obj_vocab = load_json(VG_DIR / "vg_object_vocab.json")
    rel_vocab = load_json(VG_DIR / "vg_predicate_vocab.json")
    
    num_obj_classes = len(obj_vocab)
    num_rel_classes = len(rel_vocab)
    
    print(f"   Objets: {num_obj_classes}")
    print(f"   Relations: {num_rel_classes}")
    
    # ==================== Dataset ====================
    print("\n📦 Chargement du dataset...")
    full_dataset = VGRelationDataset(
        data_root=VG_DIR,
        use_precomputed_features=True,
        max_pairs_per_image=256,  # Réduit pour éviter OOM
        negative_ratio=1.0,
        min_objects=2
    )
    
    print(f"   Total scènes: {len(full_dataset)}")
    
    # Split train/val
    val_size = int(VAL_SPLIT * len(full_dataset))
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"   Train:   {len(train_dataset)}")
    print(f"   Val:  {len(val_dataset)}")
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # ==================== Modèle ====================
    print("\n🤖 Initialisation du modèle...")
    
    config = RelationModelConfig(
        visual_dim=FEAT_DIM,
        obj_emb_dim=128,
        geom_dim=16,
        hidden_dim=HIDDEN_DIM,
        num_predicates=num_rel_classes,
        dropout=0.3
    )
    
    model = RelationModel(
        cfg=config,
        num_object_classes=num_obj_classes
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p. numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    
    # ==================== Loss & Optimizer ====================
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler. ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=2,
        verbose=True
    )
    
    # ==================== Training Loop ====================
    print("\n🚀 Début de l'entraînement.. .\n")
    
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch}/{NUM_EPOCHS}")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        epoch_time = time.time() - start_time
        
        # Scheduler step
        scheduler.step(val_loss)
        
        # Log
        print(f"\n📊 Résultats Epoch {epoch}:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss:    {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"   Time: {epoch_time:.1f}s")
        
        # Sauvegarder le meilleur modèle
        if val_acc > best_val_acc: 
            best_val_acc = val_acc
            checkpoint_path = CHECKPOINT_DIR / "best_model.pth"
            torch. save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, checkpoint_path)
            print(f"   ✅ Nouveau meilleur modèle sauvegardé: {val_acc:.2f}%")
        
        # Sauvegarder checkpoint régulier
        if epoch % 5 == 0:
            checkpoint_path = CHECKPOINT_DIR / f"checkpoint_epoch_{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model. state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config':  config,
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, checkpoint_path)
            print(f"   💾 Checkpoint sauvegardé: epoch {epoch}")
    
    print(f"\n{'='*70}")
    print(f"✅ Entraînement terminé!")
    print(f"   Meilleure Val Acc: {best_val_acc:.2f}%")
    print(f"   Modèle sauvegardé:  {CHECKPOINT_DIR / 'best_model.pth'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()