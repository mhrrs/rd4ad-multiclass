# 12/6/2025:
- create better training system for this model
- needs to allow for differing models and model training files
- start creating multi-class latent space model
-# created init_start.py system that trains and evals every model
-# trained multi-class latent space model (and it works really well)
- - trained on single and multi-class


# 12/10/2025:
- walk through what eval methods we need to compare to rd4ad:
- - AUROC per class, S_al per class (anomaly scoring metric),
- modify single_class_mce init_start.py file so that you can loop over each class

# 12/13/2025:
-# create visualization that shows how the centers get seperated in 3d space
- -# is there anyway to show how the data clusters between like 10 different epochs (essentially it should pull it into tighter clusters)
- go over eval_overlays and work on batching all training and aggregating results into one place
- add PRO (per region overlap)
- work on getting better visualizations with top k

# 01/31/2025:
- change some of the structuring of your models so that you can call all of them at once in a training queue or whatever else.
- verify that the evaluation PRO metric is working correctly
- fix the issue with your overlay
- use init_start method for simplicity

# 02/28/2026:
- create better way to accumulate results for comparison.
- download rd4ad git repo and get their results for each class... I don't know why I'm getting such different results having already copied their entire architecture, training, and evaluation code.
