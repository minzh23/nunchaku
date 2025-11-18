"""
Generate a toy rotary embedding for testing fused_qkv_norm_rottary.

This script creates txt_ids and img_ids, generates rotary embeddings,
and saves them in the format expected by the test.
"""

import os
import torch
from nunchaku.models.embeddings import NunchakuFluxPosEmbed, pack_rotemb
from nunchaku.utils import pad_tensor

# Configuration
batch_size = 2
txt_seq_len = 128
img_seq_len = 256
head_dim = 128  # HEAD_DIM from fused.py

# Create txt_ids: shape (128, 3), all zeros
txt_ids = torch.zeros(txt_seq_len, 3, dtype=torch.long)
print(f"txt_ids shape: {txt_ids.shape}")

# Create img_ids: shape (256, 3)
# First column: all 0
# Second and third columns: 16x16 grid coordinates
# (0,0), (0,1), ..., (0,15), (1,0), (1,1), ..., (15,15)
img_ids = torch.zeros(img_seq_len, 3, dtype=torch.long)
for i in range(16):  # rows (0 to 15)
    for j in range(16):  # cols (0 to 15)
        idx = i * 16 + j
        img_ids[idx, 0] = 0  # First column always 0
        img_ids[idx, 1] = i  # Row coordinate
        img_ids[idx, 2] = j  # Column coordinate

print(f"img_ids shape: {img_ids.shape}")
print(f"img_ids sample (first 5):\n{img_ids[:5]}")
print(f"img_ids sample (last 5):\n{img_ids[-5:]}")

# Concatenate txt_ids and img_ids
ids = torch.cat((txt_ids, img_ids), dim=0)
print(f"ids shape (after concat): {ids.shape}")

# Create pos_embed
# Using typical values: dim=head_dim, theta=10000, axes_dim=[16, 56, 56]
# Note: axes_dim should match the actual axes dimensions, but for testing we use reasonable defaults
axes_dim = [16, 56, 56]  # Typical values for FLUX
pos_embed = NunchakuFluxPosEmbed(dim=head_dim, theta=10000, axes_dim=axes_dim)

# Generate rotary embedding
# pos_embed.forward returns shape (B, 1, tokens, head_dim/2, 1, 2)
image_rotary_emb = pos_embed(ids)
print(f"image_rotary_emb shape (after pos_embed): {image_rotary_emb.shape}")

# Expected shape after pos_embed: (1, 1, tokens, head_dim/2, 1, 2)
# We need to expand to batch_size=2
# First, reshape to remove the extra dimension if needed
assert image_rotary_emb.ndim == 6
assert image_rotary_emb.shape[0] == 1
assert image_rotary_emb.shape[1] == 1
assert image_rotary_emb.shape[2] == txt_seq_len + img_seq_len  # 256 tokens

# Reshape to (1, tokens, head_dim/2, 1, 2)
image_rotary_emb = image_rotary_emb.reshape([1, txt_seq_len + img_seq_len, *image_rotary_emb.shape[3:]])
print(f"image_rotary_emb shape (after reshape): {image_rotary_emb.shape}")

# Split into txt and img parts
rotary_emb_txt = image_rotary_emb[:, :txt_seq_len, ...]
rotary_emb_img = image_rotary_emb[:, txt_seq_len:, ...]
rotary_emb_single = image_rotary_emb

print(f"rotary_emb_txt shape: {rotary_emb_txt.shape}")
print(f"rotary_emb_img shape: {rotary_emb_img.shape}")

# Expand to batch_size=2 by repeating
rotary_emb_txt = rotary_emb_txt.repeat(batch_size, 1, 1, 1, 1)
rotary_emb_img = rotary_emb_img.repeat(batch_size, 1, 1, 1, 1)
rotary_emb_single = rotary_emb_single.repeat(batch_size, 1, 1, 1, 1)

print(f"rotary_emb_txt shape (after batch expansion): {rotary_emb_txt.shape}")
print(f"rotary_emb_img shape (after batch expansion): {rotary_emb_img.shape}")

# Pad and pack for kernel version
rotary_emb_txt_padded = pad_tensor(rotary_emb_txt, 256, 1)
rotary_emb_img_padded = pad_tensor(rotary_emb_img, 256, 1)
rotary_emb_single_padded = pad_tensor(rotary_emb_single, 256, 1)

# Pack
rotary_emb_txt = pack_rotemb(rotary_emb_txt_padded)
rotary_emb_img = pack_rotemb(rotary_emb_img_padded)
rotary_emb_single = pack_rotemb(rotary_emb_single_padded)

print(f"\nrotary_emb_txt shape (after pack): {rotary_emb_txt.shape}")
print(f"rotary_emb_img shape (after pack): {rotary_emb_img.shape}")
print(f"rotary_emb_single shape (after pack): {rotary_emb_single.shape}")

# Save the packed rotary embedding
# For the test, we'll save rotary_emb_single as it's what's used in fused_qkv_norm_rottary
output_path = os.path.join(os.path.dirname(__file__), "rotary_emb.pt")
torch.save(rotary_emb_single, output_path)
print(f"\nSaved packed rotary embedding to: {output_path}")
print(f"Shape: {rotary_emb_single.shape}")
print(f"Dtype: {rotary_emb_single.dtype}")

# Also save txt and img separately for reference (packed versions)
output_path_txt = os.path.join(os.path.dirname(__file__), "rotary_emb_txt.pt")
output_path_img = os.path.join(os.path.dirname(__file__), "rotary_emb_img.pt")
torch.save(rotary_emb_txt, output_path_txt)
torch.save(rotary_emb_img, output_path_img)
print(f"Also saved packed rotary_emb_txt to: {output_path_txt}")
print(f"Also saved packed rotary_emb_img to: {output_path_img}")

# Generate identity matrix version (no rotation)
# For identity matrix: sin=0.0, cos=1.0
print("\n" + "="*60)
print("Generating identity matrix version (no rotation)...")
print("="*60)

# Create identity rotary embedding: shape (B, M, D//2, 1, 2)
# where [..., 0] = sin = 0.0, [..., 1] = cos = 1.0
total_seq_len = txt_seq_len + img_seq_len
identity_rotary_emb = torch.zeros(1, total_seq_len, head_dim // 2, 1, 2, dtype=torch.float32)
identity_rotary_emb[..., 0] = 0.0  # sin = 0.0
identity_rotary_emb[..., 1] = 1.0  # cos = 1.0

print(f"identity_rotary_emb shape (before batch expansion): {identity_rotary_emb.shape}")

# Split into txt and img parts
identity_rotary_emb_txt = identity_rotary_emb[:, :txt_seq_len, ...]
identity_rotary_emb_img = identity_rotary_emb[:, txt_seq_len:, ...]
identity_rotary_emb_single = identity_rotary_emb

# Expand to batch_size=2 by repeating
identity_rotary_emb_txt = identity_rotary_emb_txt.repeat(batch_size, 1, 1, 1, 1)
identity_rotary_emb_img = identity_rotary_emb_img.repeat(batch_size, 1, 1, 1, 1)
identity_rotary_emb_single = identity_rotary_emb_single.repeat(batch_size, 1, 1, 1, 1)

print(f"identity_rotary_emb_txt shape (after batch expansion): {identity_rotary_emb_txt.shape}")
print(f"identity_rotary_emb_img shape (after batch expansion): {identity_rotary_emb_img.shape}")

# Pad and pack for kernel version
identity_rotary_emb_txt_padded = pad_tensor(identity_rotary_emb_txt, 256, 1)
identity_rotary_emb_img_padded = pad_tensor(identity_rotary_emb_img, 256, 1)
identity_rotary_emb_single_padded = pad_tensor(identity_rotary_emb_single, 256, 1)

# Pack
identity_rotary_emb_txt = pack_rotemb(identity_rotary_emb_txt_padded)
identity_rotary_emb_img = pack_rotemb(identity_rotary_emb_img_padded)
identity_rotary_emb_single = pack_rotemb(identity_rotary_emb_single_padded)

print(f"\nidentity_rotary_emb_txt shape (after pack): {identity_rotary_emb_txt.shape}")
print(f"identity_rotary_emb_img shape (after pack): {identity_rotary_emb_img.shape}")
print(f"identity_rotary_emb_single shape (after pack): {identity_rotary_emb_single.shape}")

# Save the packed identity rotary embedding
output_path_identity = os.path.join(os.path.dirname(__file__), "rotary_emb_identity.pt")
torch.save(identity_rotary_emb_single, output_path_identity)
print(f"\nSaved packed identity rotary embedding to: {output_path_identity}")
print(f"Shape: {identity_rotary_emb_single.shape}")
print(f"Dtype: {identity_rotary_emb_single.dtype}")

# Also save txt and img separately for reference (packed versions)
output_path_identity_txt = os.path.join(os.path.dirname(__file__), "rotary_emb_identity_txt.pt")
output_path_identity_img = os.path.join(os.path.dirname(__file__), "rotary_emb_identity_img.pt")
torch.save(identity_rotary_emb_txt, output_path_identity_txt)
torch.save(identity_rotary_emb_img, output_path_identity_img)
print(f"Also saved packed identity_rotary_emb_txt to: {output_path_identity_txt}")
print(f"Also saved packed identity_rotary_emb_img to: {output_path_identity_img}")

