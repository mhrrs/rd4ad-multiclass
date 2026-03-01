# Description: breakdown of multi-class rd4ad project

# Step 1: recreate the RD4AD model with its specific pipeline (nothing fancy here)
DATE: 12/6/2025 => Finished this last week, now moving on to creating the multi-environment setting using the latent space in step two. 
RESULTS => [pixel_level AUROC: 0.9082 | Image_level AUROC: 0.7815]

# Step 2: create multi-class version of RD4AD with a latent space that is structured via KD+Center Loss function
- Currently implemented, trained, and evaluated. Having a hard time with a few classes and so I'm reading into why; however, the results are promising enough to me that i think this can work.

# Step 3: create object detector
- train it by treating each class at its own center like above
- because reconstruction scores have a max error, lets flip the expectation from RD4AD which expects low error from normal images to then do object detection by expecting high reconstruction error for most images, and when low reconstruction error happens then an image we know we trained on has appeared in the image.
- - this is probably worth testing out first before doing anything else.

# OPERATIONAL INFO FOR USE ON JARVIS:
# 1) Point PATH at the same Conda root as the working shell
export PATH="/home/ubuntu/miniconda3/condabin:/home/ubuntu/miniconda3/bin:$PATH"

# 2) Load the Conda shell functions
eval "$(/home/ubuntu/miniconda3/bin/conda shell.bash hook)"

# 3) Activate the env
conda activate rd4ad_env
