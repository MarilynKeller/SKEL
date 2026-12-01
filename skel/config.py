import os

package_directory = os.path.dirname(os.path.abspath(__file__))

skel_folder = os.path.join(package_directory, '../data/skel')
skel_v3_folder = os.path.join(skel_folder, 'v3') # SKEL v3 model files, skel_{gender}_v{version}.pkl
smpl_folder = os.path.join(package_directory, '../data/')
fitting_mask_file = os.path.join(package_directory, 'alignment/riggid_parts_mask.pkl')
default_config_file = os.path.join(package_directory, 'alignment/default_config.yaml')