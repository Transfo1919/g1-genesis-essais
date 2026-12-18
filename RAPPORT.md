# Rapport de session — G1 dans Genesis, imitation learning "kompa"

## 1. Ce qui a été construit (fonctionnel)

| Étape | Statut |
|---|---|
| Installation Genesis World + PyTorch CUDA 13 (RTX 5090, Blackwell) | ✅ |
| Chargement du G1 (29 DoF) depuis l'URDF officiel Unitree | ✅ |
| Streaming vidéo live via caméra + Flask + tunnel SSH | ✅ |
| Station debout : PD statique → politique RL officielle Unitree (`unitree_rl_gym`) | ✅ |
| IMU (pelvis + torse) intégrées, offsets réels de l'URDF | ✅ |
| Installation Genesis-Humanoid (framework d'imitation RL complet) | ✅ |
| Conversion du pkl (PromptHMR+GMR) vers le format motion unifié | ✅ |
| Entraînement PPO teacher sur le clip "kompa" (20s, 614 frames) — run 1 : 6000 itérations | ✅ (résultat insuffisant) |
| Ajout des mains RH56E2 (boîte de collision, 700g, sans mesh) | ✅ |
| Run 2 : 20000 itérations, `ActionRatePenalty` 0.2→1.5, `TorquePenalty` 0.0001→0.001 | ✅ |

## 2. Le problème central

Le robot **ne tombe jamais** (0% de terminaison sur les deux runs) et suit *approximativement* le mouvement (erreur angulaire moyenne passée de 22° à 15° entre les deux runs), mais **la chorégraphie n'est pas reconnaissable** — confirmé par toi visuellement sur les deux vidéos d'évaluation, et même sur le **rejeu cinématique brut du pkl** (sans RL, sans physique).

## 3. Hypothèses testées et éliminées

| Hypothèse | Test effectué | Résultat |
|---|---|---|
| Mauvaise convention de quaternion (`root_rot`) | Comparaison avec la doc GMR/video2robot (`xyzw` confirmé) + test visuel (pieds au sol après correction) | ❌ Éliminée — convention correcte |
| Calibration GMR sur une frame non-neutre (danseur déjà en mouvement à la frame 0) | Hypothèse plausible, non testée en pratique | ⚠️ Non tranchée |
| Différence de modèle G1 (axe/signe d'articulation) entre GMR et Genesis | Vérifié : GMR utilise le même dépôt source (`unitreerobotics/unitree_ros`) que nous | ❌ Éliminée — même source |
| Ordre des colonnes `dof_pos` incorrect dans notre script Genesis | Diagnostic dédié : animation articulation par articulation, confirmé visuellement (genoux, coudes gauche/droite) | ❌ Éliminée — mapping correct |
| **Trajectoire du bassin (`root_pos`/`root_rot`) mal interprétée dans le temps** | Non testé — dernier axe d'investigation proposé avant l'arrêt de la session | 🔴 **Piste la plus probable restante, non vérifiée** |

## 4. Point de contradiction non résolu

Le fichier `.pkl` (`waist_kompa_pelvis_rot5.pkl`) est **identique** à celui utilisé sur Isaac Sim où le résultat était correct. Comme l'ordre des articulations et la convention de quaternion sont confirmés corrects côté Genesis, la différence doit venir d'un point non encore isolé — le candidat le plus probable est la façon dont **la trajectoire de position/orientation du bassin dans le temps** (pas juste sa valeur à une frame) est appliquée en boucle, potentiellement combinée à :
- Un axe X/Y de `root_pos` non vérifié (seule la hauteur Z avait été jugée plausible)
- Un effet de la rotation globale de +135° appliquée uniformément, qui masque potentiellement un problème sous-jacent différent

## 5. Prochaine étape recommandée (à la reprise)

Isoler le mouvement du bassin seul : figer toutes les 29 articulations à leur valeur par défaut, et animer **uniquement** `root_pos`/`root_rot` à travers la vraie trajectoire du pkl, en observant si le déplacement de la base seule est déjà incohérent (trajectoire erratique, sauts, rotations qui ne collent pas au rythme de la musique).

## 6. Fichiers et emplacements clés (sur le serveur)

- Pkl source : `~/motions/waist_kompa_pelvis_rot5.pkl`
- Pkl converti (format Genesis-Humanoid) : `~/Genesis-Humanoid/assets/motion/custom/waist_kompa_pelvis_rot5.pkl`
- URDF avec mains RH56E2 : `~/Genesis-Humanoid/assets/robot/unitree_g1/g1_29dof_rh56e2_hands.urdf`
- Checkpoint run 1 (6000 iter) : `~/Genesis-Humanoid/logs/ppo_gs_teleop/20260909_093400/checkpoints/checkpoint_6000.pt`
- Checkpoint run 2 (20000 iter, mains + pénalités ajustées) : `~/Genesis-Humanoid/logs/kompa_v2/20260909_161520/checkpoints/checkpoint_19800.pt`
- Config d'entraînement v2 : `EnvArgsRegistry["g1_motion_teacher_v2"]` dans `src/env/gs_env/sim/envs/config/registry.py`
- Script de rejeu cinématique brut : `~/raw_replay_record.py`
- Script de diagnostic DOF par DOF : `~/dof_diagnostic.py`
