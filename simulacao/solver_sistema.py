"""
Módulo: solver_sistema.py
Descrição: Solver acoplado para o sistema de equações de semicondutores (Poisson + Continuidade n + Continuidade p).
           Implementa o Ciclo de Gummel para encontrar a solução auto-consistente ψ, n, p.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from .constantes import CARGA_ELEMENTAR, CONSTANTE_BOLTZMANN
from .poisson_solver import resolver_poisson_equilibrio
from .continuidade_eletron import resolver_continuidade_eletron
from .continuidade_buraco import resolver_continuidade_buraco

# É necessário um solver de Poisson fora do equilíbrio para o loop Gummel
# O solver_poisson_equilibrio assume n e p dados por Boltzmann quasi-Fermi levels fixos?
# Não, assume equilíbrio térmico (Ef constante).
# Para Gummel, precisamos de resolver Poisson dado n e p (quase-fixos) ou melhor:
# Poisson não-linear: eps*div(grad(psi)) = -q(p(psi) - n(psi) + C)
# Onde p(psi) = ni * exp((Efi_p - q*psi)/kT) -> Não, n e p são variáveis.
# No passo Gummel do Poisson: n e p são atualizados via níveis de Quasi-Fermi estimados?
# Em Gummel padrão:
# 1. Resolver Poisson(psi) usando n_old, p_old mas linearizando a dependência exponencial de n(psi), p(psi)
#    eps * div grad psi - q(ni*exp((Efp-psi)/vt) - ...) -> Newton no Poisson
#    Isso requer Efn e Efp fixos deste passo. Efn = psi - vt*ln(n/ni).
# 2. Resolver Continuidade n(psi_new) -> novo n
# 3. Resolver Continuidade p(psi_new) -> novo p
# 4. Repetir.

# Como meu solver_poisson_equilibrio é específico para EQ, preciso de um solver Poisson genérico
# ou adaptar o existente. O existente usa Newton para p-n+C=0 onde p,n dependem de psi.
# Se eu fornecer quasi-Fermi levels como parâmetros, posso usar a mesma lógica.

def resolver_poisson_gummel(x_nodes, psi_old, Efn, Efp, Nd, Na, temperatura=300):
    """
    Resolve Poisson assumindo Efn e Efp fixos (Gummel step).
    n = ni * exp((psi - Efn)/vt)
    p = ni * exp((Efp - psi)/vt)
    """
    # Adaptação do solver de equilíbrio
    # Em equilíbrio Efn = Efp = 0 (referência).
    # Aqui Efn e Efp variam com x.
    # Vamos re-implementar aqui ou importar uma versão generalizada.
    # Para brevidade, implementamos uma versão generalizada aqui que chama o núcleo lógico se possível,
    # mas como a dependência de n e p mudou (agora dependem de Efn/Efp locais), melhor re-escrever o resíduo.
    pass # Implementação abaixo

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from .silicio_props import PERMISSIVIDADE_SI
from .concentracao_intrinseca import concentracao_intrinseca_ni

def solver_poisson_nao_equilibrio(x_nodes, psi_init, quasi_fermi_n, quasi_fermi_p, Nd, Na, temperatura=300, tol=1e-6):
    N = len(x_nodes)
    q = CARGA_ELEMENTAR
    epsilon = PERMISSIVIDADE_SI * 1e-2 
    vt = (CONSTANTE_BOLTZMANN * temperatura) / q
    ni = concentracao_intrinseca_ni(temperatura)
    
    psi = psi_init.copy()
    dopagem = Nd - Na
    
    for iteracao in range(20):
        h = np.diff(x_nodes)
        
        main_diag = np.zeros(N)
        upper_diag = np.zeros(N-1)
        lower_diag = np.zeros(N-1)
        F = np.zeros(N)
        
        # n = ni * exp( (psi - phi_n) / vt )
        # p = ni * exp( (phi_p - psi) / vt )
        # qF_n e qF_p em Volts (phi_n, phi_p)
        
        n = ni * np.exp((psi - quasi_fermi_n)/vt)
        p = ni * np.exp((quasi_fermi_p - psi)/vt)
        
        rho = q * (p - n + dopagem)
        drho_dpsi = -(q/vt) * (p + n)
        
        for k in range(1, N-1):
            h_im1 = h[k-1]
            h_i = h[k]
            avg_h = 0.5 * (h_im1 + h_i)
            
            c_plus = epsilon / h_i
            c_minus = epsilon / h_im1
            c_center = -(c_plus + c_minus)
            
            F[k] = c_plus*psi[k+1] + c_center*psi[k] + c_minus*psi[k-1] + rho[k]*avg_h
            
            main_diag[k] = c_center + drho_dpsi[k]*avg_h
            upper_diag[k] = c_plus
            lower_diag[k-1] = c_minus
            
        # BCs
        main_diag[0] = 1.0; F[0] = 0.0
        main_diag[N-1] = 1.0; F[N-1] = 0.0
        
        sparse_mat = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1], format='csr')
        delta = spsolve(sparse_mat, -F)
        
        psi += delta
        if np.linalg.norm(delta, np.inf) < tol:
            return psi
            
    return psi


def resolver_sistema_completo(x_nodes, Nd, Na, G_opt, V_aplicado=0.0, temperatura=300):
    """
    Resolve o sistema completo para uma dada tensão aplicada.
    """
    q = CARGA_ELEMENTAR
    vt = (CONSTANTE_BOLTZMANN * temperatura) / q
    ni = concentracao_intrinseca_ni(temperatura)
    
    # 1. Solução Inicial (Equilíbrio)
    # Contatos: Em x=0 (frente), V=V_aplicado? Não, contato base terra, frente V?
    # Geralmente x=0 é iluminado. x=W fundo.
    # V_bias no contato p (base)? Ou n (emissor)?
    # Assumindo p-type base, n-type emitter (frente).
    # Emissor (x=0) aterrado ou V?
    # Convenção: V_aplicado no contato P (traseira) relativo ao N? Ou V_fwd?
    # Vamos aplicar V_aplicado no ânodo em relação ao cátodo.
    # Célula n+ p p+. N+ (frente) cátodo. P (base) ânodo.
    # V_fwd > 0 significa Potencial(P) > Potencial(N).
    # Se x=0 é N+ e x=W é P+. Então Psi(W) - Psi(0) = Vbi - V_fwd.
    # Vamos fixar psi[0] = 0 (referência n+). Então psi[W] = Vbi - V_app ???
    # Não. Em equilíbrio psi[0] ~ kt/q ln(Nd/ni). psi[W] ~ -kt/q ln(Na/ni).
    # V_contact = psi[W] - psi[0] = -phi_p - phi_n = - (Eg/q - ...) roughly -0.7V.
    # Com bias V, a diferença muda.
    # Vamos resolver Poisson eq com BCs modificadas?
    # Melhor: Quasi-Fermi levels split.
    # phi_n(0) = 0. phi_p(W) = V_aplicado.
    # Contatos Ohmicos: n0, p0 de equilíbrio nas pontas, mas phi varia.
    
    # Passo 1: Equilíbrio com V=0 para chutar psi
    psi = resolver_poisson_equilibrio(x_nodes, Nd, Na, temperatura)
    
    # Ajustar BCs para bias
    # Manter psi[0] fixo (referência). Ajustar psi[W] += V_app?
    # Sim, se o contato traseiro sobe V_app.
    psi_eq = psi.copy()
    psi[len(x_nodes)-1] = psi_eq[len(x_nodes)-1] + V_aplicado 
    # Interpolar linearmente o bias inicial?
    # psi += V_aplicado * (x / x_max) -> ajuda convergência
    
    n = ni * np.exp(psi / vt) # Aprox inicial
    p = ni * np.exp(-psi / vt)
    
    # Loop Gummel
    for it in range(50):
        psi_old = psi.copy()
        
        # Calcular níveis de Quasi-Fermi a partir de n, p atuais
        # phi_n = psi - vt * ln(n/ni)
        # phi_p = psi + vt * ln(p/ni)
        # Limitar n, p para evitar log(0)
        n = np.maximum(n, 1e0)
        p = np.maximum(p, 1e0)
        
        phi_n = psi - vt * np.log(n/ni)
        phi_p = psi + vt * np.log(p/ni)
        
        # BCs para Phi
        # Em x=0 (n+ contato): ohmico -> phi_n = phi_p = V_anode? Não, x=0 é catodo (ref 0V).
        # phi_n[0] = 0. phi_p[0] = 0.
        # Em x=W (p+ contato): ohmico -> phi_n = phi_p = V_app.
        phi_n[0] = 0.0; phi_p[0] = 0.0
        phi_n[-1] = V_aplicado; phi_p[-1] = V_aplicado
        
        # 2. Atualizar Psi (usando Phi fixos)
        # Importante: manter BCs de Psi consistentes
        # Contato ohmico: n, p em equilíbrio térmico com os metais.
        # n(0) = n0(0), p(0) = p0(0).
        # psi(0) tq n0 = ni exp((psi-phi_n)/vt) -> psi fixo pelo nível de dopagem e phi_n=0.
        # Logo psi nas bordas é fixo (Dirichlet) se doping fixo.
        psi = solver_poisson_nao_equilibrio(x_nodes, psi, phi_n, phi_p, Nd, Na, temperatura)
        
        # 3. Resolver Continuidade N
        n = resolver_continuidade_eletron(x_nodes, psi, n, p, Nd, Na, G_opt, temperatura)
        
        # 4. Resolver Continuidade P
        p = resolver_continuidade_buraco(x_nodes, psi, n, p, Nd, Na, G_opt, temperatura)
        
        # Convergência
        err_psi = np.linalg.norm(psi - psi_old, np.inf)
        if err_psi < 1e-4:
            # print(f"Gummel convergido em {it} iterações. Erro: {err_psi:.2e}")
            break
            
    return psi, n, p
