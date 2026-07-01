"""
Construction du vocabulaire pour les captions
Utilise les region descriptions de Visual Genome
"""

import json
from pathlib import Path
from collections import Counter
from typing import List, Dict
import re


class VocabularyBuilder:
    """Construit un vocabulaire à partir des captions"""
    
    def __init__(
        self,
        min_word_freq: int = 5,
        max_vocab_size: int = 10000,
    ):
        self.min_word_freq = min_word_freq
        self.max_vocab_size = max_vocab_size
        
        # Tokens spéciaux
        self.pad_token = '<PAD>'
        self. unk_token = '<UNK>'
        self.bos_token = '<BOS>'
        self.eos_token = '<EOS>'
        
        self.word2idx = {}
        self.idx2word = {}
        self.word_freq = Counter()
        
    def tokenize(self, text: str) -> List[str]:
        """Tokenize simple"""
        # Lowercase
        text = text.lower()
        
        # Remove punctuation sauf apostrophes
        text = re.sub(r"[^\w\s']", ' ', text)
        
        # Split
        tokens = text.split()
        
        return tokens
    
    def build_from_captions(self, captions: List[str]):
        """
        Construit le vocabulaire depuis une liste de captions
        
        Args:
            captions:  Liste de strings
        """
        print(f"🔨 Construction du vocabulaire...")
        print(f"   Nombre de captions: {len(captions)}")
        
        # Compter les mots
        for caption in captions:
            tokens = self.tokenize(caption)
            self.word_freq. update(tokens)
        
        print(f"   Mots uniques: {len(self.word_freq)}")
        
        # Filtrer par fréquence
        filtered_words = [
            word for word, freq in self.word_freq.items()
            if freq >= self. min_word_freq
        ]
        
        print(f"   Après filtrage (min_freq={self.min_word_freq}): {len(filtered_words)}")
        
        # Trier par fréquence
        sorted_words = sorted(filtered_words, key=lambda w: self.word_freq[w], reverse=True)
        
        # Limiter taille
        if len(sorted_words) > self.max_vocab_size - 4:  # -4 pour tokens spéciaux
            sorted_words = sorted_words[:self.max_vocab_size - 4]
        
        print(f"   Vocabulaire final: {len(sorted_words) + 4} mots")
        
        # Créer mappings
        # Tokens spéciaux en premier
        special_tokens = [self.pad_token, self.bos_token, self.eos_token, self.unk_token]
        
        self.word2idx = {token: idx for idx, token in enumerate(special_tokens)}
        
        for word in sorted_words:
            if word not in self.word2idx:
                self.word2idx[word] = len(self.word2idx)
        
        self.idx2word = {idx: word for word, idx in self. word2idx.items()}
        
        print(f"✅ Vocabulaire construit:  {len(self.word2idx)} tokens")
        
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encode texte → indices"""
        tokens = self.tokenize(text)
        
        indices = []
        
        if add_special_tokens:
            indices.append(self.word2idx[self.bos_token])
        
        for token in tokens: 
            indices.append(self.word2idx. get(token, self.word2idx[self.unk_token]))
        
        if add_special_tokens:
            indices.append(self.word2idx[self. eos_token])
        
        return indices
    
    def decode(self, indices: List[int], skip_special_tokens: bool = True) -> str:
        """Decode indices → texte"""
        words = []
        
        special_indices = {
            self.word2idx[self.pad_token],
            self.word2idx[self.bos_token],
            self.word2idx[self.eos_token],
        }
        
        for idx in indices:
            if skip_special_tokens and idx in special_indices:
                continue
            
            word = self.idx2word. get(idx, self.unk_token)
            
            if word == self.eos_token:
                break
            
            words.append(word)
        
        return ' '.join(words)
    
    def save(self, path: Path):
        """Sauvegarde vocabulaire"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        vocab_data = {
            'word2idx': self.word2idx,
            'idx2word': {int(k): v for k, v in self.idx2word.items()},
            'word_freq': dict(self.word_freq. most_common(100)),  # Top 100 pour info
            'config': {
                'min_word_freq': self.min_word_freq,
                'max_vocab_size': self.max_vocab_size,
                'vocab_size': len(self.word2idx),
                'pad_token': self.pad_token,
                'unk_token': self.unk_token,
                'bos_token':  self.bos_token,
                'eos_token': self.eos_token,
            }
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Vocabulaire sauvegardé:  {path}")
    
    @classmethod
    def load(cls, path: Path):
        """Charge vocabulaire"""
        with open(path, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        
        vocab = cls(
            min_word_freq=vocab_data['config']['min_word_freq'],
            max_vocab_size=vocab_data['config']['max_vocab_size']
        )
        
        vocab.word2idx = vocab_data['word2idx']
        vocab.idx2word = {int(k): v for k, v in vocab_data['idx2word'].items()}
        vocab.word_freq = Counter(vocab_data. get('word_freq', {}))
        
        vocab.pad_token = vocab_data['config']['pad_token']
        vocab.unk_token = vocab_data['config']['unk_token']
        vocab.bos_token = vocab_data['config']['bos_token']
        vocab.eos_token = vocab_data['config']['eos_token']
        
        print(f"✅ Vocabulaire chargé: {len(vocab.word2idx)} tokens")
        
        return vocab
    
    @property
    def pad_idx(self):
        return self.word2idx[self. pad_token]
    
    @property
    def unk_idx(self):
        return self.word2idx[self.unk_token]
    
    @property
    def bos_idx(self):
        return self.word2idx[self.bos_token]
    
    @property
    def eos_idx(self):
        return self.word2idx[self.eos_token]
    
    def __len__(self):
        return len(self.word2idx)


def build_vg_vocabulary(
    vg_dir: Path,
    output_path: Path,
    min_word_freq: int = 5,
    max_vocab_size:  int = 10000,
):
    """
    Construit vocabulaire depuis Visual Genome region descriptions
    
    Args: 
        vg_dir: Chemin vers data/visual_genome
        output_path: Où sauvegarder le vocab
        min_word_freq:  Fréquence minimum
        max_vocab_size: Taille max du vocabulaire
    """
    vg_dir = Path(vg_dir)
    
    # Chercher region_descriptions. json
    possible_paths = [
        vg_dir / "region_descriptions.json",
        vg_dir / "vg_region_descriptions.json",
    ]
    
    region_desc_path = None
    for path in possible_paths:
        if path.exists():
            region_desc_path = path
            break
    
    if region_desc_path is None: 
        raise FileNotFoundError(f"region_descriptions.json non trouvé dans {vg_dir}")
    
    print(f"📂 Chargement captions:  {region_desc_path}")
    
    with open(region_desc_path, 'r', encoding='utf-8') as f:
        region_data = json.load(f)
    
    # Extraire toutes les captions
    all_captions = []
    
    for img_data in region_data: 
        regions = img_data.get('regions', [])
        for region in regions:
            phrase = region.get('phrase', '')
            if phrase:
                all_captions.append(phrase)
    
    print(f"📝 Captions trouvées: {len(all_captions)}")
    
    if len(all_captions) == 0:
        raise ValueError("Aucune caption trouvée!")
    
    # Construire vocabulaire
    vocab_builder = VocabularyBuilder(
        min_word_freq=min_word_freq,
        max_vocab_size=max_vocab_size
    )
    
    vocab_builder.build_from_captions(all_captions)
    
    # Sauvegarder
    vocab_builder. save(output_path)
    
    # Stats
    print(f"\n📊 Statistiques:")
    print(f"   Total captions: {len(all_captions)}")
    print(f"   Vocab size: {len(vocab_builder)}")
    print(f"   PAD idx: {vocab_builder. pad_idx}")
    print(f"   BOS idx: {vocab_builder. bos_idx}")
    print(f"   EOS idx:  {vocab_builder.eos_idx}")
    print(f"   UNK idx: {vocab_builder.unk_idx}")
    
    # Exemples
    print(f"\n🔤 Exemples:")
    for i, caption in enumerate(all_captions[: 3]):
        print(f"   Caption:  {caption}")
        encoded = vocab_builder.encode(caption)
        print(f"   Encoded: {encoded}")
        decoded = vocab_builder.decode(encoded)
        print(f"   Decoded: {decoded}\n")
    
    return vocab_builder


def main():
    """Build vocabulary from VG"""
    from pathlib import Path
    
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    VG_DIR = PROJECT_ROOT / "data" / "visual_genome"
    OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "caption_vocab.json"
    
    build_vg_vocabulary(
        vg_dir=VG_DIR,
        output_path=OUTPUT_PATH,
        min_word_freq=5,
        max_vocab_size=10000
    )


if __name__ == "__main__":
    main()