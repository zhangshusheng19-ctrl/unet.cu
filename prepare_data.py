import os
import argparse
import numpy as np
from tqdm import tqdm
from utils import list_sdf_files_recursive, add_dict_to_argparser
try:
    from openbabel import pybel
except ImportError:
    raise ImportError("Please install openbabel: pip install openbabel-wheel")


def create_argparser():
    defaults = dict(
        data_dir=".",
        output_dir=".",
        output_name="",
        max_atoms=50,  # maximum number of atoms to consider
        grid_size=32,  # 3D grid size
        box_size=10.0,  # angstroms, size of the bounding box
    )
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser
    

def molecule_to_voxel_grid(mol, grid_size=32, box_size=10.0, num_atom_types=20):
    """
    Convert a 3D molecule to a voxel grid representation.
    
    Args:
        mol: pybel Molecule object with 3D coordinates
        grid_size: size of the 3D grid (grid_size x grid_size x grid_size)
        box_size: size of the bounding box in angstroms
        num_atom_types: number of atom types to encode
    
    Returns:
        voxel_grid: numpy array of shape (num_atom_types + 1, grid_size, grid_size, grid_size)
                   Channel 0: density channel (sum of all atoms)
                   Channels 1-num_atom_types: one-hot encoded atom types
    """
    # Initialize voxel grid
    voxel_grid = np.zeros((num_atom_types + 1, grid_size, grid_size, grid_size), dtype=np.float32)
    
    # Get atomic coordinates
    coords = []
    atom_types = []
    
    for atom in mol.atoms:
        if atom.coords is not None:
            x, y, z = atom.coords
            coords.append([x, y, z])
            atom_types.append(atom.atomicnum)
    
    if len(coords) == 0:
        return voxel_grid
    
    coords = np.array(coords)
    
    # Center the molecule
    coords_centered = coords - coords.mean(axis=0)
    
    # Normalize to [-box_size/2, box_size/2]
    coords_normalized = coords_centered / box_size * grid_size + grid_size / 2
    
    # Clip to grid bounds
    coords_normalized = np.clip(coords_normalized, 0, grid_size - 1)
    
    # Populate voxel grid using Gaussian smearing
    sigma = 1.0  # Gaussian width
    for i, (coord, atom_type) in enumerate(zip(coords_normalized, atom_types)):
        x, y, z = coord
        
        # Create a small Gaussian around each atom position
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                for dz in range(-3, 4):
                    ix = int(x) + dx
                    iy = int(y) + dy
                    iz = int(z) + dz
                    
                    if 0 <= ix < grid_size and 0 <= iy < grid_size and 0 <= iz < grid_size:
                        dist_sq = dx*dx + dy*dy + dz*dz
                        gaussian = np.exp(-dist_sq / (2 * sigma * sigma))
                        
                        # Density channel
                        voxel_grid[0, ix, iy, iz] += gaussian
                        
                        # Atom type channel (use atomic number as index, capped)
                        type_idx = min(atom_type, num_atom_types)
                        voxel_grid[type_idx, ix, iy, iz] += gaussian
    
    return voxel_grid


def extract_and_save_molecules_to_bin(data_dir: str, output_file: str, 
                                       max_atoms: int = 50, grid_size: int = 32, 
                                       box_size: float = 10.0):
    sdf_files = list_sdf_files_recursive(data_dir)
    
    header = np.zeros(256, dtype=np.int32)
    header[0] = 20240621  # magic number for molecules
    header[1] = len(sdf_files)  # number of molecules
    header[2] = 20 + 1  # channels (num_atom_types + 1 for density)
    header[3] = grid_size  # grid size (depth)
    header[4] = grid_size  # grid size (height)
    header[5] = grid_size  # grid size (width)
    header[6] = int(box_size * 100)  # box size in angstroms * 100
    header[7] = max_atoms  # max atoms

    valid_mol_count = 0
    with open(output_file, "wb") as f:
        f.write(header.tobytes())
        print(f"writing molecules to {output_file}")
        for sdf_file in tqdm(sdf_files):
            try:
                mols = list(pybel.readfile("sdf", sdf_file))
                if len(mols) == 0:
                    continue
                mol = mols[0]
                
                # Check if molecule has 3D coordinates
                has_3d = all(atom.coords is not None for atom in mol.atoms if atom.coords is not None)
                if not has_3d or len([a for a in mol.atoms if a.coords is not None]) == 0:
                    continue
                
                voxel_grid = molecule_to_voxel_grid(mol, grid_size=grid_size, box_size=box_size)
                
                # Only save if molecule has atoms
                if voxel_grid[0].sum() > 0:
                    f.write(voxel_grid.astype("float32").tobytes())
                    valid_mol_count += 1
                    
            except Exception as e:
                print(f"Error processing {sdf_file}: {e}")
                continue
    
    # Update header with actual count
    header[1] = valid_mol_count
    with open(output_file, "r+b") as f:
        f.seek(0)
        f.write(header.tobytes())
    
    print(f"Successfully processed {valid_mol_count} molecules out of {len(sdf_files)} files")


def load_mol_from_bin(filename: str):
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
        assert header[0] == 20240621, "Bad magic number"
        n_mols = header[1]
        C = header[2]
        D = header[3]  # depth
        H = header[4]  # height
        W = header[5]  # width
        box_size = header[6] / 100.0  # convert back to angstroms
        max_atoms = header[7]
        
        mols = np.frombuffer(f.read(n_mols * C * D * H * W * 4), dtype=np.float32)
        mols = mols.reshape(n_mols, C, D, H, W)

    return mols, {"box_size": box_size, "max_atoms": max_atoms}


if __name__ == "__main__":
    parser = create_argparser()
    args = parser.parse_args()
    output_name = args.output_name
    if not output_name:
        output_name = os.path.basename(args.data_dir) + ".bin"
        if not output_name:
            raise ValueError("Please provide an output name")
    output_file = os.path.join(args.output_dir, output_name)
    extract_and_save_molecules_to_bin(
        args.data_dir, 
        output_file,
        max_atoms=args.max_atoms,
        grid_size=args.grid_size,
        box_size=args.box_size
    )
    print("Done")