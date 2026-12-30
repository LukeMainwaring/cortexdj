# CortexDJ Roadmap

> Forward-looking plan. Shipped features are documented in [README.md](../README.md).
> Pretrained model details: [pretrained-models-analysis.md](research/pretrained-models-analysis.md). Dataset catalog: [datasets-analysis.md](research/datasets-analysis.md).

## Phase 1: Near-term polish

- Public demo mode — pre-loaded DEAP sessions anyone can explore without EEG hardware or Spotify auth; reuses seeded sessions and the shipped `SessionVisualization`
- True time-frequency spectrogram — per-channel STFT heatmap (frequency on y-axis, color = power), distinct from the stacked band-power area chart already shipped
- Session comparison dashboard — side-by-side `SessionVisualization` renders for two session IDs

## Phase 2: Real EEG Datasets

- SEED dataset support (15 participants, film clips) — adds discrete emotion labels (positive/neutral/negative) alongside DEAP's continuous valence/arousal
- AMIGOS dataset support (40 participants, short + long video clips)
- DREAMER + MAHNOB-HCI + FACED via [EEGain](https://github.com/EmotionLab/EEGain) — leave-one-dataset-out generalization eval; FACED specifically enables direct REVE-comparison (see [datasets-analysis.md](research/datasets-analysis.md) Tier A / Path A)
- Adopt EEGain as the unified dataset layer (DEAP/SEED/SEED-IV/DREAMER/MAHNOB-HCI/AMIGOS preprocessing standardized to 128 Hz / 4-s windows); plug CBraMod heads on top — supersedes the earlier "dataset-agnostic loader" line item
- MNE-Python raw data preprocessing — ICA artifact removal, re-referencing

## Phase 3: Live BCI Device Integration

- Muse 2 headband support via muselsl/pylsl
- Synthetic 4-channel EEG generator for hardware-free Muse pipeline development (TP9/AF7/AF8/TP10 @ 256 Hz)
- Real-time EEG stream ingestion endpoint
- Live classification during Spotify playback
- WebSocket stream for live brain state updates — targets the existing inline `<SessionVisualization>` chart
- CBraMod real-time inference latency benchmark (<500ms target for 4s segments)
- 32ch→4ch transfer accuracy benchmark (CBraMod, REVE, LUNA) — Muse 2 montage masked on DEAP
- Per-user calibration — 5-min baseline recording; prereq for adaptive playlist quality
- Adaptive playlist — skip/queue tracks based on live brain state

## Phase 4: Advanced ML

- Quadrant classifier on raw windows: models trained from scratch (a real EEGNet or similar) against the linear classifier, on Modal through `train-classifier-modal`. The first stage, bigger models on the same band features, is done: a small MLP and a channel-graph model both scored below the linear classifier ([the comparison](../.scratch/band-feature-models/issues/08-the-comparison-run.md)). This stage reuses that comparison's rules: ten fold seeds, a model replaces the linear one only if it wins by about 0.03 balanced accuracy, and a gain of about 0.01 is detectable
- Quadrant classifier from a fine-tuned CBraMod: the same comparison, only if the raw-window stage leaves more to want. Comes before the pretrained-encoder sweep below
- Quadrant classifier recipe search: vary `TrainingRecipe` (bands, window, epochs, regularization) by calling `train_participant(participant_id, data_dir, recipe)`, a plain function built for a sweep or Modal wrapper to call as it is; scored on the same within-subject split and metric as the comparison
- EEG data augmentation — Gaussian noise, temporal jittering, channel dropout
- Extend the autoresearch harness (readable at the `pre-port` tag under `backend/autoresearch/`, currently EEGNet-only) to the contrastive encoder and multi-GPU fan-out, on the Modal wrapper in `cortexdj/training/modal_app.py`, whose image builds in under a minute
- Evaluate pretrained encoders beyond CBraMod — CodeBrain (smallest-diff swap; shares the `(B, n_chans, n_times)` input contract), EEGPT, BENDR, REVE, LUNA — as drop-in backbone replacements (note: REVE's emotion benchmark is FACED, not DEAP, so DEAP numbers need direct measurement)
- Plot TSception (Ding 2020, DEAP-benchmarked) and DGCNN (Song 2018, the SEED graph baseline) as from-scratch comparators in the encoder sweep above — separates foundation-model pretraining wins from architecture wins
- Personalized fine-tuning — few-shot adaptation of the CBraMod encoder to individual users on top of DEAP fine-tuning
- Cross-session trend analysis — track embedding trajectories across sessions
- Attention visualization — transformer attention weights as channel/timepoint importance maps (consider EEGMiner's learnable Gaussian filters + PLV connectivity as a non-attention interpretability comparator)
- Discrete emotion classification — add a positive/neutral/negative head once SEED support lands (Phase 2); DEAP itself ships only continuous valence/arousal/dominance/liking
- (Stretch) HBN-EEG intermediate-pretraining stage — masked-prediction or relative-positioning on 3,000-subject movie-watching data, between public CBraMod backbone and DEAP fine-tuning. Gated on Phase 2 / EEG↔CLAP work identifying a representation-quality bottleneck. See [datasets-analysis.md](research/datasets-analysis.md) Tier C / Path C.

## Phase 5: Spotify Deep Integration

- "Now Playing" correlation — persist live EEG + track metadata during Spotify playback, then classify brain state per track (depends on Phase 3 live-stream endpoint)
- Playlist from chosen tracks — build a new playlist from tracks the user picked, such as the top 5 retrieved; today a new playlist can only be built from a mood
- Library analysis — scan user's saved tracks and predict brain-state compatibility
- Collaborative filtering — "users with similar brain patterns also liked..."
- Audio feature correlation — correlate Spotify energy/danceability/acousticness with arousal/valence from `EegSegment`
- Genre brain mapping — aggregate brain states by Spotify genre

### Deferred research: EEG↔CLAP contrastive retrieval

An EEG-to-audio contrastive encoder was wired end-to-end (`ml/contrastive*.py`, `features/retrieval/service.py`, `track_audio_embeddings` pgvector index) but does not produce usable retrieval signal at DEAP scale — within-subject cross-trial eval also plateaued at the per-pool uniform-random baseline, ruling out subject transfer as the bottleneck. Four-second EEG windows encode mood/arousal/attention, not the timbral and harmonic track identity that dominates LAION-CLAP audio embeddings.

Directions that would make this tractable:

- Per-user calibration + continual learning from explicit (thumbs) and implicit (skip/replay) in-app feedback
- Longer-integration EEG windows (30s+) or multimodal fusion (skin conductance, fNIRS) to raise per-inference SNR
- Retrieve against emotion-quadrant centroids rather than specific track identities, aligning the target with what EEG actually encodes
- Re-train on music-listening datasets (MUSIN-G, NMED-T, NMED-H, OpenMIIR) where EEG was recorded during music perception and full-song audio is provided alongside — replaces DEAP's video-clip-with-30s-iTunes-preview chain at every weak link. See [datasets-analysis.md](research/datasets-analysis.md) Tier B / Path B.

## Phase 6: Platform

- User authentication (OAuth or magic link)
- Multi-user session management
- Cloud deployment (Railway/Render) with model versioning

## Technical Debt

- Expand pytest suite — async integration tests with model mocking
- Frontend test infrastructure — zero current coverage on `frontend/components/`

## Backlog

Ideas not yet promoted into a phase above.

- **Discovery mode** — play new tracks and label brain response to build a preference model (depends on Phase 3 live BCI)
- **Social playlists** — "music that makes both of us relaxed" from two users' brain data (depends on Phase 6 multi-user)
- **Time-of-day patterns** — learn circadian preferences (morning calming, noon energizing) from longitudinal per-user history
- **API access** — REST endpoints for third-party integrations (other music apps, research tools)
- **Research mode** — BIDS-format data export for academic use
