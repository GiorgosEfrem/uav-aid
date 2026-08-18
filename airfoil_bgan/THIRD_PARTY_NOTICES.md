# Third-Party Notices

This directory contains software derived from or based on the
Bézier Generative Adversarial Network (Bézier-GAN) implementation
developed by the Informatics for Design, Engineering, And Learning
(IDEAL) Lab.

## Bézier-GAN

Original project:
Bézier Generative Adversarial Networks

Original authors:
Wei Chen, Kevin Chiu, and Mark D. Fuge

Copyright:
Copyright (c) 2020 The Informatics for Design, Engineering, And Learning
(IDEAL) Lab

License:
MIT License

The UAV-AID implementation contains adapted and modified components of the original Bézier-GAN implementation. Modifications made
for UAV-AID are not part of the original Bézier-GAN project and are
maintained as part of the UAV-AID repository.

## Citation

Users of the Bézier-GAN component should cite:

Chen, W., Chiu, K., & Fuge, M. D. (2020).
Airfoil Design Parameterization and Optimization Using Bézier Generative
Adversarial Networks.
AIAA Journal, 58(11), 4723–4735.

## Use within UAV-AID

UAV-AID uses the Bézier-GAN representation to generate the airfoil
sections associated with the released latent coordinates. The model maps
an eight-dimensional latent representation to Bézier-parameterized
airfoil coordinates.

The UAV-AID-specific scripts, modifications, data interfaces, and
release utilities are distributed under the license of the UAV-AID
repository unless otherwise stated. The original Bézier-GAN components
remain subject to their original MIT License.

## UAV-AID Trained Model

The trained model checkpoint contained in `bgan_8_0/` was trained by the
UAV-AID authors using the Bézier-GAN implementation and airfoil geometries
from the UIUC Airfoil Coordinates Database.

The checkpoint was not obtained from or redistributed from the original
Bézier-GAN project. It was trained specifically for the UAV-AID workflow
using an eight-dimensional latent representation and zero-dimensional
generator noise.

The trained checkpoint is therefore an UAV-AID-generated artifact. The
underlying `gan.py` implementation remains derived from the original
Bézier-GAN software and is subject to its original MIT License and
attribution requirements.