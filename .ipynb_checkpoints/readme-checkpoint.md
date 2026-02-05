# Description: A full dive into the representational power of the latent space.
- at some point I can just go ahead and add the full FPN

# Step 1: recreate the RD4AD model with its specific pipeline (nothing fancy here)
DATE: 12/6/2025 => Finished this last week, now moving on to creating the multi-environment setting using the latent space in step two. 
RESULTS => [pixel_level AUROC: 0.9082 | Image_level AUROC: 0.7815]

# Step 2: create multi-class version of RD4AD with a latent space that is structured via KD+Center Loss function

# Step 3: create object detector (maybe do a single class at first just for the concept? or fuck it?)
- train it by treating each class at its own center like above
- each class is a cutout of objects from annotations with noise replaced as the background
- - this could allow for VERY flexible augmentation strategies with even the same data

# Adding prototypes (aka one-shotting classes):
- just simulate the space.... if you're training the latent space with a KD algorithm... then the latent space might be algebraic. I think that means you could find dimensions from other samples and then use them as a guide for augmenting the features in this new space that might have very few samples
- - [NOTE]: you will have to retrain the pipeline.... however you might not need that much data


# OPERATIONAL INFO:

# 1) Point PATH at the same Conda root as the working shell
export PATH="/home/ubuntu/miniconda3/condabin:/home/ubuntu/miniconda3/bin:$PATH"

# 2) Load the Conda shell functions
eval "$(/home/ubuntu/miniconda3/bin/conda shell.bash hook)"

# 3) Activate the env
conda activate rd4ad_env




# COMPARING RD4AD to MCE:
- gather auroc per class (modify the init_start script to loop over each path and send it as an argument to the train and eval.py files)