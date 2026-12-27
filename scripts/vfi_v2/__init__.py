"""
Modul inti VFI v2 (Stage 05–07). Impor berat (RAFT, DISTS, LPIPS, checkpoint) bersifat lazy;
paket ini sendiri tidak memuat bobot maupun memakai GPU saat diimpor.

  rife_refine_models      : RifeFrozenWithRefineNet (RIFE beku + residual zero-init)
  raft_splat_unet         : RaftSplatSynthesisNet (RAFT_AnimeRun beku + softmax splat + U-Net)
  losses_and_ema          : VFILoss (Charbonnier + Laplacian L1 + lambda*DISTS), AdamW 1-D, ModelEMA
  metrics_and_stats_1080p : Evaluator1080p, bijeksi manifest, bootstrap, Wilcoxon, Holm, RQ2, C3
  blind_ab_packager       : paket penilaian blind A/B dengan kunci tersegel
"""
