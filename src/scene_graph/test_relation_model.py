import torch
from pathlib import Path
import json
from PIL import Image
import random

from src.scene_graph.relation_model import RelationModel, RelationModelConfig
from src.scene_graph.vg_dataset import VGRelationDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "relation_model"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model(checkpoint_path, device):
    """Charge le modèle depuis un checkpoint"""
    print(f"\n📂 Chargement du checkpoint:  {checkpoint_path. name}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Charger vocabulaires
    obj_vocab = load_json(VG_DIR / "vg_object_vocab.json")
    rel_vocab = load_json(VG_DIR / "vg_predicate_vocab.json")
    
    num_obj_classes = len(obj_vocab)
    num_rel_classes = len(rel_vocab)
    
    # Créer le modèle
    config = checkpoint. get('config')
    if config is None: 
        # Si pas sauvegardé, recréer la config
        config = RelationModelConfig(
            visual_dim=1024,
            obj_emb_dim=128,
            geom_dim=16,
            hidden_dim=512,
            num_predicates=num_rel_classes,
            dropout=0.3
        )
    
    model = RelationModel(cfg=config, num_object_classes=num_obj_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✅ Modèle chargé:")
    print(f"   Epoch: {checkpoint['epoch']}")
    print(f"   Val Acc: {checkpoint['val_acc']:.2f}%")
    
    # Créer les mappings inverses
    idx_to_obj = {v:  k for k, v in obj_vocab.items()}
    idx_to_rel = {v: k for k, v in rel_vocab.items()}
    
    return model, idx_to_obj, idx_to_rel


def predict_relations(model, sample, idx_to_obj, idx_to_rel, device, top_k=5):
    """
    Prédit les relations pour un sample du dataset. 
    
    Returns:
        List of (subject, predicate, object, confidence) tuples
    """
    model.eval()
    
    with torch.no_grad():
        # Préparer les données (batch size = 1)
        obj_feats = sample["obj_feats"].unsqueeze(0).to(device)      # (1, N, D)
        obj_labels = sample["obj_labels"].unsqueeze(0).to(device)    # (1, N)
        boxes = sample["boxes"].unsqueeze(0).to(device)              # (1, N, 4)
        pair_indices = sample["pair_indices"].unsqueeze(0).to(device) # (1, P, 2)
        
        # Forward pass
        logits = model(obj_feats, obj_labels, boxes, pair_indices)  # (1, P, num_rel)
        probs = torch.softmax(logits[0], dim=-1)  # (P, num_rel)
        
        # Pour chaque paire, prendre les top-k prédictions
        relations = []
        
        for i, (subj_idx, obj_idx) in enumerate(pair_indices[0]):
            subj_idx = subj_idx.item()
            obj_idx = obj_idx. item()
            
            # Labels des objets
            subj_label = obj_labels[0, subj_idx].item()
            obj_label = obj_labels[0, obj_idx].item()
            
            subj_name = idx_to_obj. get(subj_label, f"obj_{subj_label}")
            obj_name = idx_to_obj.get(obj_label, f"obj_{obj_label}")
            
            # Top-k relations
            top_probs, top_indices = torch.topk(probs[i], k=min(top_k, probs. size(-1)))
            
            for prob, rel_idx in zip(top_probs, top_indices):
              rel_name = idx_to_rel. get(rel_idx.item(), f"rel_{rel_idx. item()}")
              confidence = prob.item()
    
    # ⚠️ SKIP <none> et <unk>
              if rel_name in ['<none>', '<unk>', 'none']: 
               continue
    
    # Filtrer les relations avec faible confiance
              if confidence > 0.01:  # Seuil très bas pour voir ce qui sort
                     relations.append({
                        'subject': subj_name,
                        'predicate': rel_name,
                        'object':  obj_name,
                        'confidence': confidence,
                        'subject_box': boxes[0, subj_idx].cpu().tolist(),
                        'object_box': boxes[0, obj_idx].cpu().tolist(),
                    })
        
        # Trier par confiance
        relations. sort(key=lambda x: x['confidence'], reverse=True)
        
        return relations


def test_on_samples(num_samples=5):
    """Teste le modèle sur quelques échantillons du dataset"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🔧 Device: {device}")
    
    checkpoint_path = CHECKPOINT_DIR / "best_model.pth"
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint non trouvé:   {checkpoint_path}")
        return
    
    model, idx_to_obj, idx_to_rel = load_model(checkpoint_path, device)
    
    print(f"\n📦 Chargement du dataset...")
    dataset = VGRelationDataset(
        data_root=VG_DIR,
        use_precomputed_features=True,
        max_pairs_per_image=256,
        negative_ratio=1.0,
        min_objects=2
    )
    
    print(f"   Total scènes: {len(dataset)}")
    print(f"\n🎲 Test sur {num_samples} échantillons aléatoires.. .\n")
    
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    for idx in indices:
        sample = dataset[idx]
        image_id = sample["image_id"]
        num_objects = sample["obj_feats"].size(0)
        num_pairs = sample["pair_indices"].size(0)
        
        print("="*80)
        print(f"📷 Image ID: {image_id}")
        print(f"   Objets: {num_objects} | Paires: {num_pairs}")
        print("-"*80)
        
        # TOP-3 prédictions
        relations = predict_relations(model, sample, idx_to_obj, idx_to_rel, device, top_k=3)
        
        # Grouper par paire pour voir les alternatives
        from collections import defaultdict
        pairs_dict = defaultdict(list)
        
        for rel in relations:
            key = (rel['subject'], rel['object'])
            pairs_dict[key].append(rel)
        
        print(f"\n🔗 Relations prédites (avec alternatives TOP-3):\n")
        
        count = 0
        for (subj, obj), rels in list(pairs_dict.items())[:10]:
            count += 1
            print(f"{count: 2d}. [{subj}] ↔ [{obj}]:")
            for i, rel in enumerate(rels[: 3], 1):
                print(f"    {i}. --{rel['predicate']}--> (conf:  {rel['confidence']:.3f})")
            print()
        
        print("\n")
    
    print("="*80)
    print("✅ Test terminé!")


def test_specific_image(image_id):
    """Teste le modèle sur une image spécifique"""
    
    device = torch.device("cuda" if torch. cuda.is_available() else "cpu")
    print(f"\n🔧 Device: {device}")
    
    checkpoint_path = CHECKPOINT_DIR / "best_model.pth"
    model, idx_to_obj, idx_to_rel = load_model(checkpoint_path, device)
    
    dataset = VGRelationDataset(
        data_root=VG_DIR,
        use_precomputed_features=True,
        max_pairs_per_image=512,
        negative_ratio=1.0,
        min_objects=2
    )
    
    found = False
    for idx in range(len(dataset)):
        sample = dataset[idx]
        if sample["image_id"] == image_id:
            found = True
            break
    
    if not found:
        print(f"❌ Image {image_id} non trouvée dans le dataset")
        return
    
    print(f"\n📷 Image ID: {image_id}")
    print(f"   Objets: {sample['obj_feats'].size(0)}")
    print(f"   Paires: {sample['pair_indices'].size(0)}")
    
    # TOP-3 prédictions
    relations = predict_relations(model, sample, idx_to_obj, idx_to_rel, device, top_k=3)
    
    # Grouper par paire
    from collections import defaultdict
    pairs_dict = defaultdict(list)
    
    for rel in relations:
        key = (rel['subject'], rel['object'])
        pairs_dict[key].append(rel)
    
    print(f"\n🔗 Relations prédites avec alternatives TOP-3:\n")
    
    count = 0
    for (subj, obj), rels in list(pairs_dict. items())[:15]:
        count += 1
        print(f"{count:2d}. [{subj}] ↔ [{obj}]:")
        for i, rel in enumerate(rels[:3], 1):
            print(f"    {i}. --{rel['predicate']}--> (conf: {rel['confidence']:.3f})")
        print()
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Test sur une image spécifique
        image_id = int(sys.argv[1])
        test_specific_image(image_id)
    else:
        # Test sur des échantillons aléatoires
        test_on_samples(num_samples=5)