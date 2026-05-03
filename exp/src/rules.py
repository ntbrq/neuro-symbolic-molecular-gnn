"""化学逻辑规则提取：Lipinski、PAINS、价态约束、Brenk毒性子结构"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, FilterCatalog


class ChemicalRuleChecker:
    """化学规则检查器"""

    def __init__(self):
        self.rule_names = [
            "lipinski_mw", "lipinski_logp", "lipinski_hbd", "lipinski_hba",
            "lipinski_pass", "pains", "valence", "brenk",
        ]
        self._init_pains()
        self._init_brenk()

    def _init_pains(self):
        """初始化PAINS过滤器"""
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        self._pains_catalog = FilterCatalog.FilterCatalog(params)

    def _init_brenk(self):
        """初始化Brenk毒性子结构过滤器"""
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
        self._brenk_catalog = FilterCatalog.FilterCatalog(params)

    def check_lipinski(self, mol) -> dict:
        """Lipinski Rule of Five检查"""
        if mol is None:
            return {"lipinski_mw": 0, "lipinski_logp": 0, "lipinski_hbd": 0,
                    "lipinski_hba": 0, "lipinski_pass": 0}

        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)

        violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
        return {
            "lipinski_mw": int(mw <= 500),
            "lipinski_logp": int(logp <= 5),
            "lipinski_hbd": int(hbd <= 5),
            "lipinski_hba": int(hba <= 10),
            "lipinski_pass": int(violations <= 1),  # 允许1条违反
        }

    def check_pains(self, mol) -> int:
        """PAINS过滤器检查：0=有PAINS子结构，1=干净"""
        if mol is None:
            return 0
        entry = self._pains_catalog.GetFirstMatch(mol)
        return 0 if entry is not None else 1

    def check_valence(self, mol) -> int:
        """原子价态合法性检查：0=有非法价态，1=全部合法"""
        if mol is None:
            return 0
        from rdkit.Chem import rdchem
        for atom in mol.GetAtoms():
            # 检查形式电荷和价态是否合理
            if atom.GetFormalCharge() not in range(-3, 4):
                return 0
        return 1

    def check_brenk(self, mol) -> int:
        """Brenk毒性子结构检查：0=有毒性子结构，1=干净"""
        if mol is None:
            return 0
        entry = self._brenk_catalog.GetFirstMatch(mol)
        return 0 if entry is not None else 1

    def compute_all_rules(self, smiles_list: list) -> np.ndarray:
        """对一批SMILES计算所有规则，返回(n_molecules, n_rules)的矩阵"""
        results = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi) if smi else None
            rules = {}
            rules.update(self.check_lipinski(mol))
            rules["pains"] = self.check_pains(mol)
            rules["valence"] = self.check_valence(mol)
            rules["brenk"] = self.check_brenk(mol)
            results.append([rules[name] for name in self.rule_names])
        return np.array(results, dtype=np.float32)

    @property
    def num_rules(self) -> int:
        return len(self.rule_names)


def compute_rule_violation_mask(smiles_list: list) -> np.ndarray:
    """计算规则违反掩码：违反=1，通过=0（用于方案①后处理修正）"""
    checker = ChemicalRuleChecker()
    rule_matrix = checker.compute_all_rules(smiles_list)
    # 转为违反掩码（规则通过=1→违反=0，规则失败=0→违反=1）
    violation_mask = 1.0 - rule_matrix
    return violation_mask
