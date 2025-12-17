import numpy as np
import json
import trimesh
from scipy.spatial import cKDTree
import open3d as o3d
import time
import argparse
import imageio
import tempfile
import os


def load_mesh(filepath):
    """Load mesh from GLB or PLY file."""
    mesh = trimesh.load(filepath, force='mesh')
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            [geom for geom in mesh.geometry.values() if isinstance(geom, trimesh.Trimesh)]
        )
    return mesh


class ContactPointMapper:
    """
    Maps contact points from one mesh to corresponding points on another mesh
    using pre-computed vertex-to-vertex correspondence (p2p_mapping).
    """
    
    def __init__(self, source_ply_path, target_ply_path, p2p_mapping_path):
        """
        Initialize the mapper with mesh files and correspondence mapping.
        
        Args:
            source_ply_path: Path to source PLY mesh file (e.g., base mesh)
            target_ply_path: Path to target PLY mesh file (e.g., cousin mesh)
            p2p_mapping_path: Path to .npy file containing vertex correspondence
                            Convention: p2p_mapping[source_idx] = target_idx
        """
        # Load meshes
        # Interchange source and target meshes to match the p2p_mapping convention
        self.source_mesh = load_mesh(source_ply_path)
        self.target_mesh = load_mesh(target_ply_path)
        
        # Load p2p mapping
        self.p2p_mapping = np.load(p2p_mapping_path)
        
        # Build KD-trees for efficient nearest neighbor queries
        self.source_kdtree = cKDTree(self.source_mesh.vertices)
        self.target_kdtree = cKDTree(self.target_mesh.vertices)
        
        print(f"Loaded source mesh: {len(self.source_mesh.vertices)} vertices")
        print(f"Loaded target mesh: {len(self.target_mesh.vertices)} vertices")
        print(f"P2P mapping shape: {self.p2p_mapping.shape}")
        
    def map_contact_point_source_to_target(self, contact_xyz):
        """
        Map a contact point from source mesh to target mesh.
        
        Method: Find nearest vertex in source mesh, map to target using p2p_mapping.
        
        Assumes p2p_mapping convention: p2p_mapping[source_idx] = target_idx
        (i.e., mapping goes from source/base to target/cousin)
        
        Args:
            contact_xyz: (3,) array of XYZ coordinates in source mesh frame
            
        Returns:
            tuple: (target_xyz, info_dict)
                - target_xyz: (3,) array of corresponding XYZ in target mesh
                - info_dict: dict with mapping details (distances, indices, etc.)
        """
        contact_xyz = np.asarray(contact_xyz)
        
        # Find nearest vertex in source mesh
        dist_source, nearest_source_idx = self.source_kdtree.query(contact_xyz)
        
        # Direct lookup: p2p_mapping[source_idx] = target_idx
        if nearest_source_idx < len(self.p2p_mapping):
            target_idx = self.p2p_mapping[nearest_source_idx]
        else:
            print(f"Warning: Source vertex {nearest_source_idx} out of mapping range")
            target_idx = nearest_source_idx if nearest_source_idx < len(self.target_mesh.vertices) else 0
        
        # Get corresponding XYZ in target mesh
        target_xyz = self.target_mesh.vertices[target_idx]
        
        info = {
            'source_contact_xyz': contact_xyz,
            'nearest_source_vertex_idx': int(nearest_source_idx),
            'nearest_source_vertex_xyz': self.source_mesh.vertices[nearest_source_idx],
            'distance_to_source_vertex': float(dist_source),
            'target_vertex_idx': int(target_idx),
            'target_xyz': target_xyz,
        }
        
        return target_xyz, info
    
    def map_multiple_points_source_to_target(self, contact_points):
        """
        Map multiple contact points from source to target.
        
        Args:
            contact_points: (N, 3) array of contact points
            
        Returns:
            tuple: (target_points, info_list)
        """
        contact_points = np.asarray(contact_points)
        target_points = []
        info_list = []
        
        for i, point in enumerate(contact_points):
            target_xyz, info = self.map_contact_point_source_to_target(point)
            target_points.append(target_xyz)
            info_list.append(info)
        
        return np.array(target_points), info_list


def visualize_morph(source_points, target_points, n_interpolation_steps=100, n_cycles=10, 
                   save_video=False, video_path=None):
    """
    Visualize morphing from source points to target points using Open3D.
    Similar to test_p2p_matching.py
    
    Args:
        source_points: (N, 3) array of source point coordinates
        target_points: (N, 3) array of target point coordinates
        n_interpolation_steps: Number of steps in animation
        n_cycles: Number of times to repeat the animation
        save_video: If True, save animation as video instead of showing interactively
        video_path: Path to save video file (e.g., 'output.mp4')
    """
    # Compute deltas
    deltas = target_points - source_points
    
    print(f"\nPoint mapping statistics:")
    print(f"  Number of points: {len(source_points)}")
    print(f"  Mean delta magnitude: {np.linalg.norm(deltas, axis=-1).mean():.4f}")
    print(f"  Max delta magnitude: {np.linalg.norm(deltas, axis=-1).max():.4f}")
    
    # Create visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=not save_video)
    opt = vis.get_render_option()
    opt.point_show_normal = False
    opt.point_size = 5.0
    
    # Normalize colors for source points (use position-based coloring)
    source_pts_min = source_points.min(axis=0, keepdims=True)
    source_pts_max = source_points.max(axis=0, keepdims=True)
    source_pts_normalized = (source_points - source_pts_min) / (source_pts_max - source_pts_min + 1e-8)
    
    # Create point cloud
    source_pcd = o3d.geometry.PointCloud()
    source_pcd.points = o3d.utility.Vector3dVector(source_points)
    source_pcd.colors = o3d.utility.Vector3dVector(source_pts_normalized)
    
    # Compute normals from deltas
    delta_norms = np.linalg.norm(deltas, axis=-1, keepdims=True) + 1e-8
    source_pcd.normals = o3d.utility.Vector3dVector(deltas / delta_norms)
    
    vis.add_geometry(source_pcd)
    
    # Set camera view
    ctr = vis.get_view_control()
    ctr.set_zoom(0.8)
    
    if save_video:
        print(f"\nRendering animation to video: {video_path}")
        print("This may take a moment...")
        frames = []
        
        for cycle in range(n_cycles):
            for i in range(n_interpolation_steps):
                frac = (i + 1) / n_interpolation_steps
                source_pcd.points = o3d.utility.Vector3dVector(source_points + deltas * frac)
                
                # Update visualization
                vis.update_geometry(source_pcd)
                vis.poll_events()
                vis.update_renderer()
                
                # Capture frame
                image = vis.capture_screen_float_buffer(do_render=True)
                frames.append((np.asarray(image) * 255).astype(np.uint8))
            
            # Progress indicator
            if (cycle + 1) % max(1, n_cycles // 10) == 0:
                print(f"  Progress: {(cycle + 1) / n_cycles * 100:.0f}%")
        
        # Save video
        print(f"Saving video with {len(frames)} frames...")
        # Use imageio's get_writer for more control and compatibility
        writer = imageio.get_writer(video_path)
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        print(f"✅ Video saved to: {video_path}")
        
    else:
        print("\nAnimating point mapping...")
        print("Source points will morph towards target points")
        
        for cycle in range(n_cycles):
            for i in range(n_interpolation_steps):
                frac = (i + 1) / n_interpolation_steps
                source_pcd.points = o3d.utility.Vector3dVector(source_points + deltas * frac)
                
                # Update visualization
                vis.update_geometry(source_pcd)
                vis.poll_events()
                vis.update_renderer()
                
                # Small delay for smooth animation
                time.sleep(0.01)
    
    vis.destroy_window()


# Example usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Contact point correspondence mapper with visualization")
    parser.add_argument("--source_ply", type=str, required=True,
                       help="Path to source PLY file")
    parser.add_argument("--target_ply", type=str, required=True,
                       help="Path to target/cousin PLY file")
    parser.add_argument("--p2p_mapping", type=str, required=True,
                       help="Path to p2p_mapping .npy file")
    parser.add_argument("--num_samples", type=int, default=2000,
                       help="Number of points to sample from source mesh")
    parser.add_argument("--visualize", action="store_true",
                       help="Show morphing animation interactively")
    parser.add_argument("--save_video", type=str, default=None,
                       help="Save animation as video file (e.g., output.mp4)")
    args = parser.parse_args()
    
    print("="*60)
    print("Contact Point Correspondence Mapper")
    print("="*60)
    
    # Step 1: Load source mesh and sample points
    source_mesh_path = args.source_ply
    print(f"\nStep 1: Loading source mesh and sampling {args.num_samples} points...")
    print(f"  Source mesh: {source_mesh_path}")
    source_mesh_for_sampling = load_mesh(source_mesh_path)
    source_sampled_points, _ = trimesh.sample.sample_surface(source_mesh_for_sampling, args.num_samples)
    print(f"  Sampled {len(source_sampled_points)} points from source mesh surface")
    
    # Step 2: Initialize mapper
    print(f"\nStep 2: Initializing contact point mapper...")
    mapper = ContactPointMapper(args.source_ply, args.target_ply, args.p2p_mapping)
    
    # Step 3: Map points from source to target
    print(f"\nStep 3: Mapping points from source to target...")
    target_mapped_points, info_list = mapper.map_multiple_points_source_to_target(source_sampled_points)
    
    print(f"  Mapped {len(target_mapped_points)} points")
    print(f"\nExample mappings:")
    for i in range(min(5, len(info_list))):
        info = info_list[i]
        print(f"  Point {i}:")
        print(f"    Source: {info['source_contact_xyz']}")
        print(f"    Target: {info['target_xyz']}")
        print(f"    Distance to nearest vertex: {info['distance_to_source_vertex']:.6f}")
    
    # Step 4: Visualize or save video
    if args.visualize:
        print(f"\nStep 4: Visualizing morphing animation interactively...")
        visualize_morph(source_sampled_points, target_mapped_points, save_video=False)
    elif args.save_video:
        print(f"\nStep 4: Saving morphing animation as video...")
        visualize_morph(source_sampled_points, target_mapped_points, 
                       save_video=True, video_path=args.save_video)
    else:
        print("\nDone! Use --visualize for interactive view or --save_video output.mp4 to save as video")
    
    print("\n" + "="*60)
    print("Mapping complete!")
    print("="*60)