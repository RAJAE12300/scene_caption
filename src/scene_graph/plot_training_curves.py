import matplotlib.pyplot as plt
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_training_log(log_file_path):
    """
    Parse le fichier de log pour extraire les métriques. 
    
    Format attendu dans les logs: 
        📊 Résultats Epoch X:
           Train Loss: Y. YYYY | Train Acc: ZZ.ZZ%
           Val Loss:    Y.YYYY | Val Acc:   ZZ.ZZ%
    """
    epochs = []
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    if not Path(log_file_path).exists():
        print(f"❌ Fichier non trouvé:  {log_file_path}")
        return None
    
    with open(log_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Regex pour extraire les résultats
    pattern = r"Résultats Epoch (\d+):\s+Train Loss:\s+([\d.]+)\s+\|\s+Train Acc:\s+([\d.]+)%\s+Val Loss:\s+([\d.]+)\s+\|\s+Val Acc:\s+([\d. ]+)%"
    
    matches = re.findall(pattern, content)
    
    for match in matches:
        epoch, train_loss, train_acc, val_loss, val_acc = match
        epochs.append(int(epoch))
        train_losses.append(float(train_loss))
        train_accs. append(float(train_acc))
        val_losses.append(float(val_loss))
        val_accs.append(float(val_acc))
    
    return {
        'epochs': epochs,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
    }


def manual_input_data():
    """
    Si tu n'as pas de fichier log, entre les données manuellement.
    """
    data = {
        'epochs': [1, 2, 7, 8, 9, 10, 15, 16, 19, 20],
        'train_losses': [1.6684, 1.4765, 1.3811, 1.3801, 1.3788, 1.3791, 1.3139, 1.3096, 1.2859, 1.2797],
        'val_losses': [1.4724, 1.4173, 1.3818, 1.3911, 1.3910, 1.3933, 1.3634, 1.3670, 1.3530, 1.3560],
        'train_accs': [65.06, 68.07, 69.13, 69.16, 69.20, 69.22, 69.93, 69.97, 70.23, 70.29],
        'val_accs': [68.43, 69.18, 69.85, 69.73, 69.77, 69.77, 70.19, 70.21, 70.42, 70.37],
    }
    return data


def plot_curves(data, save_path=None):
    """
    Crée les graphiques de training. 
    """
    epochs = data['epochs']
    train_losses = data['train_losses']
    val_losses = data['val_losses']
    train_accs = data['train_accs']
    val_accs = data['val_accs']
    
    # Style
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Loss curves
    ax1 = axes[0, 0]
    ax1.plot(epochs, train_losses, 'o-', label='Train Loss', linewidth=2, markersize=6, color='#2E86AB')
    ax1.plot(epochs, val_losses, 's-', label='Val Loss', linewidth=2, markersize=6, color='#A23B72')
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax1.set_title('Loss Curves', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # 2. Accuracy curves
    ax2 = axes[0, 1]
    ax2.plot(epochs, train_accs, 'o-', label='Train Acc', linewidth=2, markersize=6, color='#2E86AB')
    ax2.plot(epochs, val_accs, 's-', label='Val Acc', linewidth=2, markersize=6, color='#A23B72')
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Accuracy Curves', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([64, 72])
    
    # 3. Loss gap (Val - Train)
    ax3 = axes[1, 0]
    loss_gap = [v - t for v, t in zip(val_losses, train_losses)]
    ax3.plot(epochs, loss_gap, 'o-', linewidth=2, markersize=6, color='#F18F01')
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax3.fill_between(epochs, 0, loss_gap, alpha=0.3, color='#F18F01')
    ax3.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Val Loss - Train Loss', fontsize=12, fontweight='bold')
    ax3.set_title('Generalization Gap (Loss)', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Accuracy gap (Val - Train)
    ax4 = axes[1, 1]
    acc_gap = [v - t for v, t in zip(val_accs, train_accs)]
    ax4.plot(epochs, acc_gap, 's-', linewidth=2, markersize=6, color='#06A77D')
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.fill_between(epochs, 0, acc_gap, alpha=0.3, color='#06A77D')
    ax4.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Val Acc - Train Acc (%)', fontsize=12, fontweight='bold')
    ax4.set_title('Generalization Gap (Accuracy)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé:  {save_path}")
    
    plt.show()
def print_statistics(data):
    """
    Affiche des statistiques détaillées. 
    """
    epochs = data['epochs']
    train_losses = data['train_losses']
    val_losses = data['val_losses']
    train_accs = data['train_accs']
    val_accs = data['val_accs']
    
    print("\n" + "="*70)
    print("📊 STATISTIQUES D'ENTRAÎNEMENT")
    print("="*70)
    
    print(f"\n🎯 Performance:")
    print(f"   Meilleure Val Acc:      {max(val_accs):.2f}% (Epoch {epochs[val_accs.index(max(val_accs))]})")
    print(f"   Val Acc finale:        {val_accs[-1]:.2f}% (Epoch {epochs[-1]})")
    gain_total = val_accs[-1] - val_accs[0]
    print(f"   Gain total:            {gain_total:+.2f}%")
    
    print(f"\n📉 Loss:")
    print(f"   Train Loss initiale:   {train_losses[0]:.4f}")
    print(f"   Train Loss finale:     {train_losses[-1]:.4f}")
    print(f"   Val Loss initiale:     {val_losses[0]:.4f}")
    print(f"   Val Loss finale:       {val_losses[-1]:.4f}")
    reduction = train_losses[0] - train_losses[-1]
    reduction_pct = 100 * reduction / train_losses[0]
    print(f"   Réduction Train Loss:  {reduction:.4f} (-{reduction_pct:.1f}%)")
    
    print(f"\n🔍 Généralisation:")
    loss_gap_final = val_losses[-1] - train_losses[-1]
    loss_gap_pct = 100 * loss_gap_final / train_losses[-1]
    acc_gap_final = val_accs[-1] - train_accs[-1]
    print(f"   Val Loss - Train Loss:  {loss_gap_final: +.4f} ({loss_gap_pct:+.1f}%)")
    print(f"   Val Acc - Train Acc:   {acc_gap_final:+. 2f}%")
    
    if acc_gap_final >= 0:
        print(f"   ✅ Excellente généralisation (Val ≥ Train)")
    elif abs(acc_gap_final) < 2:
        print(f"   ✅ Bonne généralisation (écart < 2%)")
    elif abs(acc_gap_final) < 5:
        print(f"   ⚠️  Généralisation correcte (écart < 5%)")
    else:
        print(f"   ❌ Overfitting détecté (écart > 5%)")
    
    print(f"\n📈 Progression:")
    if len(epochs) >= 3:
        early_gain = val_accs[2] - val_accs[0] if len(val_accs) > 2 else 0
        late_gain = val_accs[-1] - val_accs[-3] if len(val_accs) > 2 else 0
        print(f"   Gain epochs 1-3:       +{early_gain:. 2f}%")
        print(f"   Gain dernières 3:      +{late_gain:.2f}%")
        
        if abs(late_gain) < 0.3:
            print(f"   ⚠️  Plateau atteint (gains < 0.3%)")
        else:
            print(f"   ✅ Progression continue")
    
    print("\n" + "="*70 + "\n")

def main():
    print("\n🎨 Génération des courbes d'entraînement.. .\n")
    
    # Option 1: Charger depuis un fichier log
    # log_path = PROJECT_ROOT / "training. log"
    # data = parse_training_log(log_path)
    
    # Option 2: Données manuelles (utilise ça)
    data = manual_input_data()
    
    if data is None or len(data['epochs']) == 0:
        print("❌ Aucune donnée disponible!")
        return
    
    print(f"✅ {len(data['epochs'])} epochs chargés\n")
    
    # Afficher les statistiques
    print_statistics(data)
    
    # Créer les graphiques
    save_path = PROJECT_ROOT / "training_curves.png"
    plot_curves(data, save_path=save_path)


if __name__ == "__main__":
    main()