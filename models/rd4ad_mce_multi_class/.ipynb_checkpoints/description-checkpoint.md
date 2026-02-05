# how does this differ from regular rd4ad?
- we change the OCE (one class embedding) to MCE (multi class embedding) by implementing a loss function that pushes the different 'classes' away from each other within the latent space.
- - I say 'classes' because they aren't really identified as that by the system at all. Its more that the loss function allows the system to learn to generate images from specific areas in the latent space that the function constricts them to. The model never actually learns that they are classes though, it just learns what is abnormal. This takes advantage of the opposite of what KL Divergence typically does in a VAE, instead of providing continuity, it is modified with a center-loss and inter loss function that force it to be continuous within its classes but not the entire space.

encoder -> mff (multi-feature fusion) -> mce (multi-class embedding) -> decoder

