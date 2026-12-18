# g1-genesis-essais

Essais pour faire danser le **Unitree G1** (danse kompa) dans le simulateur **Genesis**, avec le cadre d'apprentissage par imitation [Genesis-Humanoid](https://github.com/UMass-Embodied-AGI/Genesis-Humanoid).

> **Piste en pause, pas aboutie.** Le robot tient debout et suit le mouvement de loin, mais la danse n'est pas reconnaissable. Le même geste fonctionne dans Isaac Sim et dans mjlab (voir le dépôt video2g1). Le détail est dans [RAPPORT.md](RAPPORT.md).

## Démarche et état

![Démarche et hypothèses](docs/schemas/demarche.png)

- Le geste vient de la pipeline vidéo (PromptHMR puis GMR) : un clip de 20 s, 614 images.
- Le G1 a 29 articulations, plus des mains RH56E2 simplifiées (une boîte de 700 g par main, sans maillage).
- Deux entraînements PPO : 6 000 puis 20 000 itérations, avec des pénalités plus fortes sur les à-coups et le couple au deuxième.
- Le robot ne tombe jamais. L'erreur moyenne sur les angles passe de 22° à 15°, mais la chorégraphie reste méconnaissable.
- Même le **rejeu brut** du fichier, sans physique ni apprentissage, est faux : le problème est donc dans la lecture du mouvement, pas dans l'entraînement.

## Captures

**Rejeu brut du geste, sans physique** (`raw_replay_record.py`)

![Rejeu brut](docs/medias/raw_replay.jpg)

**Politique du premier entraînement, 6 000 itérations**

![Évaluation run 1](docs/medias/kompa_eval.jpg)

**Politique du deuxième entraînement, 20 000 itérations, avec les mains**

![Évaluation run 2](docs/medias/kompa_eval_v2.jpg)

Les vidéos complètes sont dans [videos/](videos/).

## Contenu

| Fichier | Rôle |
|---|---|
| [RAPPORT.md](RAPPORT.md) | rapport complet : ce qui marche, hypothèses testées, prochaine étape |
| [convert_kompa.py](convert_kompa.py) | convertit le `.pkl` de GMR au format de mouvement de Genesis-Humanoid |
| [add_rh56e2_hands.py](add_rh56e2_hands.py) | crée l'URDF du G1 avec les mains RH56E2 |
| [assets/g1_29dof_rh56e2_hands.urdf](assets/g1_29dof_rh56e2_hands.urdf) | l'URDF produit |
| [genesis_registry.patch](genesis_registry.patch) | ajouts aux registres de Genesis-Humanoid : configuration `g1_motion_teacher_v2` et robot `g1_rh56e2_hands` |
| [examples/record_kompa.py](examples/record_kompa.py) | joue une politique entraînée et enregistre la vidéo |
| [raw_replay_record.py](raw_replay_record.py) | rejoue le geste sans physique (avec le lacet de 135° ajouté) |
| [dof_diagnostic.py](dof_diagnostic.py) | anime les articulations une par une pour vérifier leur ordre |
| [videos/](videos/) | vidéos des trois essais |

## Remettre en place

Les scripts s'exécutent depuis un clone de Genesis-Humanoid (commit `b36c778`) :

```bash
git clone https://github.com/UMass-Embodied-AGI/Genesis-Humanoid.git
cd Genesis-Humanoid
git checkout b36c778
git apply ../g1-genesis-essais/genesis_registry.patch
cp ../g1-genesis-essais/*.py .
cp ../g1-genesis-essais/examples/record_kompa.py examples/
cp ../g1-genesis-essais/assets/g1_29dof_rh56e2_hands.urdf assets/robot/unitree_g1/
```

Les politiques entraînées (environ 1,5 Go) ne sont pas dans ce dépôt ; elles restent sur le PC de calcul, dans `Genesis-Humanoid/logs/`.

## Prochaine étape, si on reprend

Figer les 29 articulations et n'animer que le bassin (`root_pos`, `root_rot`) le long de sa vraie trajectoire. Si le bassin seul bouge déjà de façon incohérente, la cause est là.
