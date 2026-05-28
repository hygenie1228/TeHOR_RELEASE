cd thirdparties
git clone https://github.com/IDEA-Research/Grounded-Segment-Anything.git
cd Grounded-Segment-Anything

python -m pip install -e segment_anything
cd GroundingDINO
python setup.py build
python setup.py install