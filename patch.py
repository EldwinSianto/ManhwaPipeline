import os, json, shutil
from huggingface_hub import snapshot_download, hf_hub_download

print('1. Membuat direktori lokal untuk tokenizer yang sehat...')
local_dir = 'fixed_trocr'
os.makedirs(local_dir, exist_ok=True)

print('2. Mendownload base files TrOCR (tanpa symlink)...')
trocr_path = snapshot_download('microsoft/trocr-base-printed')
for item in os.listdir(trocr_path):
    s = os.path.join(trocr_path, item)
    d = os.path.join(local_dir, item)
    if os.path.isfile(s):
        shutil.copy2(s, d)

print('3. Menginjeksi file vocab RoBERTa yang hilang...')
vocab = hf_hub_download('roberta-large', 'vocab.json')
merges = hf_hub_download('roberta-large', 'merges.txt')
tok_json = hf_hub_download('roberta-large', 'tokenizer.json')

shutil.copy2(vocab, os.path.join(local_dir, 'vocab.json'))
shutil.copy2(merges, os.path.join(local_dir, 'merges.txt'))
shutil.copy2(tok_json, os.path.join(local_dir, 'tokenizer.json'))

print('4. Memperbaiki typo XLMRoberta...')
config_path = os.path.join(local_dir, 'tokenizer_config.json')
with open(config_path, 'r') as f:
    cfg = json.load(f)

cfg['tokenizer_class'] = 'RobertaTokenizer'
with open(config_path, 'w') as f:
    json.dump(cfg, f, indent=2)

print('5. Mengetes dari direktori lokal...')
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(local_dir)
print('PATCH SUKSES! Tokenizer siap digunakan dari folder lokal.')
