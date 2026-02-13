"""
Módulo: silicio_props.py
Descrição: Propriedades intrínsecas do Silício cristalino (c-Si) utilizadas na simulação.
Autor: Luiz Tiago Wilcke
"""

from .constantes import PERMISSIVIDADE_VACUO

# Propriedades do Material (Silício a 300K)
PERMISSIVIDADE_RELATIVA_SI = 11.68  # Estática
PERMISSIVIDADE_SI = PERMISSIVIDADE_RELATIVA_SI * PERMISSIVIDADE_VACUO
DENSIDADE_SI = 2.329  # g/cm^3
PESO_ATOMICO_SI = 28.0855  # g/mol
NUMERO_AVOGADRO = 6.02214076e23  # mol^-1

# Densidade de átomos de Si
DENSIDADE_ATOMICA_SI = (DENSIDADE_SI / PESO_ATOMICO_SI) * NUMERO_AVOGADRO  # cm^-3
# Aproximadamente 5e22 átomos/cm^3

# Estrutura Cristalina
CONSTANTE_REDE_A = 5.431e-10  # m (5.431 Angstroms)
ESTRUTURA = "Diamante"
