import os, json, stat
from huggingface_hub import snapshot_download

print('1. Mengakses file config Magi v2...')
magi_path = snapshot_download('ragavsachdeva/magiv2')
config_file = os.path.join(magi_path, 'config.json')

os.chmod(config_file, stat.S_IWRITE)
with open(config_file, 'r') as f:
    cfg = json.load(f)

print('2. Memperbaiki konfigurasi backbone...')
if 'detection_model_config' in cfg:
    # Jika backbone_config bernilai null, kita buatkan dictionary baru
    if cfg['detection_model_config'].get('backbone_config') is None:
        cfg['detection_model_config']['backbone_config'] = {'model_type': 'resnet'}
    else:
        cfg['detection_model_config']['backbone_config']['model_type'] = 'resnet'
    print(' -> model_type resnet berhasil disuntikkan!')

with open(config_file, 'w') as f:
    json.dump(cfg, f, indent=2)

print('PATCH BACKBONE SUKSES! Silakan jalankan script utama lagi.')
