from typing import Dict, List
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen, rdMolDescriptors

DESCRIPTOR_NAMES: List[str] = [
    "MolWt",
    "LogP",
    "TPSA",
    "HBD",
    "HBA",
    "RotatableBonds",
    "RingCount",
    "AromaticRingCount",
    "FractionCSP3",
    "HeavyAtomCount",
    "MolMR",
    "FormalCharge",
]

def calculate_descriptors(mol: Chem.Mol) -> Dict[str, float]:
    """Calculate the fixed descriptor set used by the trained model."""
    if mol is None:
        raise ValueError("RDKit molecule is None.")

    return {
        "MolWt": float(Descriptors.MolWt(mol)),
        "LogP": float(Crippen.MolLogP(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "HBD": float(Lipinski.NumHDonors(mol)),
        "HBA": float(Lipinski.NumHAcceptors(mol)),
        "RotatableBonds": float(Lipinski.NumRotatableBonds(mol)),
        "RingCount": float(rdMolDescriptors.CalcNumRings(mol)),
        "AromaticRingCount": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "FractionCSP3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "HeavyAtomCount": float(mol.GetNumHeavyAtoms()),
        "MolMR": float(Crippen.MolMR(mol)),
        "FormalCharge": float(Chem.GetFormalCharge(mol)),
    }

def smiles_to_descriptors(smiles: str) -> Dict[str, float]:
    """Parse SMILES and return descriptors."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return calculate_descriptors(mol)
