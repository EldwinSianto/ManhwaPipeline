import os, json, stat
from huggingface_hub import snapshot_download

print('1. Menyiapkan cache Magi v2...')
magi_path = snapshot_download('ragavsachdeva/magiv2')
config_file = os.path.join(magi_path, 'config.json')

print('2. Menyambungkan Magi ke folder tokenizer lokal...')
os.chmod(config_file, stat.S_IWRITE)
with open(config_file, 'r') as f:
    cfg = json.load(f)

cfg['ocr_pretrained_processor_path'] = os.path.abspath('fixed_trocr').replace('\\\\', '/')

with open(config_file, 'w') as f:
    json.dump(cfg, f, indent=2)

print('PATCH MAGI SUKSES! Magi sekarang membaca tokenizer yang sehat.')
