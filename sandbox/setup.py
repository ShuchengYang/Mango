from setuptools import setup, find_packages

setup(
    name='Toolsbase',
    version='0.1.4',
    description='The local avaliable toolkits', 
    packages=[  # partially installation
        'basetool',
        'object_detector',
        'orientation_estimator',
        'text_detector',
        'depth_estimator',
        'segmenter',
        'simple_vqa'
    ],
    
    package_dir={'': 'src/tools'}     # from xx import xx ;instead of from tools.xx import xx
    # modify logical root path
)