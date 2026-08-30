
The pretrained checkpoint distributed in bgan_8_0/ was trained by the UAV-AID authors on the UIUC airfoil database using the Bézier-GAN implementation of Chen et al. The model uses an eight-dimensional latent space and zero-dimensional generator noise. The checkpoint is provided to reproduce the latent-to-airfoil mapping used in constructing UAV-AID.


### B-GAN environment

Python 3.7 — pretrained B-GAN inference and latent-vector-to-airfoil reconstruction.

The pretrained B-GAN airfoil generator requires a separate legacy environment.

The model was developed and trained using Python 3.7 together with the TensorFlow version available for that environment. Because the released checkpoint depends on this software stack, changing the Python version may also require a different TensorFlow/Keras version and can introduce incompatibilities when restoring or evaluating the pretrained model.

Therefore, if you need to use the B-GAN directly (i.e. to reconstruct airfoil coordinates from the released latent vectors), use a dedicated Python 3.7 environment with the compatible TensorFlow dependencies documented under airfoil_bgan/.

For most users, direct B-GAN inference is not required because the public release already includes the generated centerline, kink, and tip airfoil coordinates in data/uav_aid_1000_wing_airfoils.csv.
