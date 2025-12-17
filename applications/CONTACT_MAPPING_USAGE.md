# Contact Point Mapping - Usage Guide

This guide shows you how to use `p2p_mapper.py` to map contact points between meshes and visualize the morphing.

## What it does

1. **Map points** to corresponding positions on target (cousin) mesh using vertex correspondence
2. **Visualize** the morphing animation showing points moving from source to target positions

## Quick Start

### Basic Usage

```bash
cd /home/wpai/controllable-digital-cousins/deps/PartField/applications

python p2p_mapping.py \
  --source_ply path_to_base_mesh_ply \
  --target_ply path_to_cousin_mesh_ply \
  --p2p_mapping .npy file \
  --num_samples 2000 \
  --visualize
```

## Use in Your Code

You can also use the `ContactPointMapper` class programmatically:

```python
from test_correspondence import ContactPointMapper, load_mesh
import trimesh
import numpy as np

# Initialize mapper
mapper = ContactPointMapper(
    source_ply_path='path/to/source.ply',
    target_ply_path='path/to/target.ply',
    p2p_mapping_path='path/to/mapping.npy'
)

# Option 1: Map a single contact point
contact_point = np.array([0.1, 0.2, 0.3])
target_xyz, info = mapper.map_contact_point_source_to_target(contact_point)
print(f"Mapped to: {target_xyz}")

# Option 2: Map multiple points at once
source_glb = load_mesh('path/to/source.glb')
sampled_points, _ = trimesh.sample.sample_surface(source_glb, 1000)
target_points, info_list = mapper.map_multiple_points_source_to_target(sampled_points)

# Save results
np.save('mapped_points.npy', target_points)
```

## Next Steps

- Try different values of `--num_samples` to see the trade-off between speed and detail
- Modify the code to save the mapped points for later use
- Use the mapped correspondences in your application (e.g., transfer contact forces, deformations, etc.)

