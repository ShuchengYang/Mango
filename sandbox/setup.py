from setuptools import setup, find_packages

setup(
    name='Toolsbase',
    version='0.1.4',
    description='The local avaliable toolkits', 
    packages=[  # partially installation
        'basetool',
        'object_detector',
        'orientation_estimator',
        'advanced_object_detector',
        'text_detector',
        'letter_detector',
        'depth_estimator',
        'segmenter',
        'generalist_solution_generator',
        'matcher',
        'image_captioner',
        'relevant_patch_zoomer',
        'simple_vqa'
    ],
    
    package_dir={'': 'src/tools'}     # from xx import xx ;instead of from tools.xx import xx
    # modify logical root path
)