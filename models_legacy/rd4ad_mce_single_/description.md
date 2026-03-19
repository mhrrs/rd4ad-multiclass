# how does this differ from regular rd4ad?
- we change the OCE class to MCE
- MCE has a different loss function associated with it and also a different embedding

encoder -> mff -> mce -> decoder



# RESULTS:
- rd4ad_mce_single_v1: using the 512 dimensions from the multi. Trained in the exact same way.
- rd4ad_mce_single_v2: smaller latent dim of 256
- rd4ad_mce_single_v3: testing on a different class to see improvements.