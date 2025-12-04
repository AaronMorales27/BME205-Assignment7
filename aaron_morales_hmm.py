import numpy as np
import sys

"""
VCF Loader for HMM/Viterbi Inbreeding Detection
------------------------------------------------
Loads a VCF file and extracts:
- genomic positions
- reference/alternate alleles
- genotype calls for 50 individuals (GT column only)
- allele frequencies p and q
"""

def load_vcf(path):
    """
    Load a VCF file and extract:
        - positions (N,)
        - REF (N,)
        - ALT (N,)
        - genotype matrix (N, K) where K = number of individuals
        - allele frequency p per position (N,)
        - allele frequency q per position (N,)

    Parameters
    ----------
    path : str
        Path to VCF file.

    Returns
    -------
    positions : np.ndarray (N,)
    ref_alleles : list of str
    alt_alleles : list of str
    genotypes : np.ndarray of ints shape (N, K)
        Genotypes encoded as:
            0 = homozygous reference (0/0, 0|0)
            1 = heterozygous (0/1, 1/0, 0|1, 1|0)
            2 = homozygous alternate (1/1, 1|1)
    p : np.ndarray (N,)
        Reference allele frequencies.
    q : np.ndarray (N,)
        Alternate allele frequencies.
    """

    positions = []
    ref_alleles = []
    alt_alleles = []
    genotype_rows = []

    with open(path, "r") as f:
        for line in f:
            if line.startswith("##"):
                continue  # metadata header lines

            if line.startswith("#CHROM"):
                header = line.strip().split("\t")
                sample_names = header[9:]  # individuals begin at column 10
                K = len(sample_names)
                # print(f"Detected {K} individuals.")
                continue

            parts = line.strip().split("\t")

            # ---- FIX: skip malformed lines ----
            if len(parts) < 8:
                # print("Skipping malformed line:", line.strip())
                continue

            _, pos, _, ref, alt = parts[:5]
            geno_fields = parts[9:]  # GT data for all individuals

            # ------------------------------
            # Parse genotype string into numeric code
            # ------------------------------
            row = []
            for gt in geno_fields:
                gt = gt.split(":")[0]    # keep only "GT" part
                alleles = gt.replace("|", "/").split("/")

                if alleles == ['.','.']:
                    # Missing data — treat as heterozygous for now
                    print('missing datapoint') # TEST
                    row.append(1)
                    continue

                a1, a2 = alleles


                if a1 == '0' and a2 == '0':
                    row.append(0)
                elif a1 == '1' and a2 == '1':
                    row.append(2)
                else:
                    row.append(1)

            genotype_rows.append(row)
            positions.append(int(pos))
            ref_alleles.append(ref)
            alt_alleles.append(alt)

    # Convert list of lists → numpy array (N, K)
    genotypes = np.array(genotype_rows, dtype=int)

    # -----------------------------------------
    # Compute allele frequencies p and q
    # -----------------------------------------
    # total alt alleles per site = sum(genotype values) / 2
    alt_counts = genotypes.sum(axis=1)

    twoN = genotypes.shape[1] * 2  # diploid → 2 alleles per person

    q = alt_counts / twoN
    p = 1 - q

    # P^2 = freq of dominant phenotype
    # 2pq = freq of hetero phenotype
    # Q^2 = freq of recessive phenotype
    return (
        np.array(positions),
        ref_alleles,
        alt_alleles,
        genotypes,
        p,
        q,
        sample_names
    )


###################################
###     HELPER FUNCTIONS        ###
###################################
ERROR_RATE = 1 / 1000

def compute_emissions(genotypes, p, q, error_rate=ERROR_RATE, eps=1e-12):
    """
    Compute observation matrix and per-individual emission probabilities.

    Parameters
    ----------
    genotypes : np.ndarray, shape (N, K)
        Values 0,1,2 (alt-allele counts) per VCF row (N positions) and individual (K samples).
    p : np.ndarray, shape (N,)
        Reference allele frequency per position.
    q : np.ndarray, shape (N,)
        Alternate allele frequency per position.
    error_rate : float
        Sequencing error rate 'e' (default 1/1000).
    eps : float
        Small floor for probabilities to avoid exact zeros before taking logs.

    Returns
    -------
    obs : np.ndarray, shape (N, K)
        0 = homozygous, 1 = heterozygous (per-site, per-individual).
    emissions : np.ndarray, shape (K, 2, N)
        emissions[i, state, t] = P(observation_t | state) for individual i.
        state 0 = inbred, state 1 = outbred.
    """

    # genotypes: (N, K)
    N, K = genotypes.shape

    # Observation: heterozygous if genotype == 1, else homozygous
    obs = (genotypes == 1).astype(int)  # shape (N, K)

    # --- Compute emission probabilities ---
    # Inbred state:
    #   P(homozygous) = 1 - e
    #   P(heterozygous) = e
    #
    # Outbred state:
    #   P(hom) = 1 - 2pq
    #   P(het) = 2pq
    
    #        Hom(0)  Het(1)
    # In (0) | 1-e     e |
    # Out(1) | 1-2pq  2pq|

    # Outbred emission per position (depends on p,q): shape (N,)
    out_het = 2.0 * p * q            # P(het | outbred)
    out_hom = 1.0 - out_het          # P(hom | outbred)

    # Inbred emissions are site-independent (only error rate matters)
    inbred_hom = 1.0 - error_rate
    inbred_het = error_rate

    # Build emission arrays per position, then broadcast across individuals
    # emis_inbred_pos: shape (N,) where value is P(obs_t|inbred) when observation is het/hom
    # We'll create per-position arrays for hom/het and then choose by obs.
    # For vectorization create 2D arrays (N, K) for each state.
    emis_inbred = np.where(obs == 0, inbred_hom, inbred_het)   # (N, K), obs T/F by 0/1, places inbred_hom or inbred_het
    # Broadcast out_hom/out_het from (N,) -> (N, K)
    emis_outbred = np.where(obs == 0, out_hom[:, None], out_het[:, None])  # (N, K)
    # if the individual’s genotype is homozygous (obs == 0), use that row’s out_hom value
    # if heterozygous (obs == 1), use that row’s out_het value

    # Clip to avoid zeros (helps if you take logs later)
    emis_inbred = np.clip(emis_inbred, eps, 1.0)
    emis_outbred = np.clip(emis_outbred, eps, 1.0)

    # Stack into shape (K, 2, N) because we run Viterbi per individual
    # currently emis arrays are (N, K) => transpose to (K, N)
    emis_inbred_T = emis_inbred.T   # (K, N)
    emis_outbred_T = emis_outbred.T # (K, N)

    # emissions[i, state, t]
    emissions = np.empty((K, 2, N), dtype=float)
    emissions[:, 0, :] = emis_inbred_T   # state 0 = inbred
    emissions[:, 1, :] = emis_outbred_T  # state 1 = outbred

    return obs, emissions

### Transition Matrix and Initial Prob Vector ###
# Per base pair transition values
P_IO = 1 / 1.5e6
P_OI = 1/ 4.0e6

PI_I = 0.5
PI_O = 0.5

# Intial Probabilities
PI = np.array([PI_I, PI_O])


def run_viterbi(emissions, positions,
                               r_IO=P_IO, r_OI=P_OI,
                               pi=PI, eps=1e-12):
    """
    Run Viterbi for all individuals while using per-interval transitions
    computed from genomic distances.

    Parameters
    ----------
    emissions : np.ndarray, shape (K, 2, N)
        emissions[i, state, t] = P(obs_t | state)
    positions : array (N,)
        genomic positions for the sites (must be increasing)
    r_IO : float
        per-base inbred->outbred rate (assignment: 1/(1.5e6))
    r_OI : float
        per-base outbred->inbred rate (assignment: 1/(4e6))
    pi : array shape (2,), initial state probabilities (default [0.5,0.5])

    Returns
    -------
    paths : list length K of arrays (N,) of 0/1 states
    """

    K, _, N = emissions.shape
    paths = []

    # precompute per-interval transition matrices (log) for each step t (1..N-1)
    # trans_log[t] is a (2,2) matrix of log transition probabilities from t-1 -> t
    trans_log = [None] * N
    # trans_log[0] = np.log(np.eye(2))  # not used, placeholder

    for t in range(1, N):
        d = int(positions[t] - positions[t-1])
        if d < 0:
            raise ValueError("Positions must be increasing")
        # probability of switching at least once across d bases:
        p_in_to_out = 1.0 - (1.0 - r_IO)**d
        p_out_to_in = 1.0 - (1.0 - r_OI)**d

        # clip to [eps, 1-eps]
        p_in_to_out = np.clip(p_in_to_out, eps, 1.0 - eps)
        p_out_to_in = np.clip(p_out_to_in, eps, 1.0 - eps)

        p_in_to_in = 1.0 - p_in_to_out
        p_out_to_out = 1.0 - p_out_to_in

        A_t = np.array([
            [p_in_to_in,  p_in_to_out],
            [p_out_to_in, p_out_to_out]
        ])
        trans_log[t] = np.log(A_t)

    logpi = np.log(pi)

    # Run per-individual Viterbi, using trans_log at each step
    for i in range(K):
        emis = np.log(emissions[i])   # shape (2, N)

        dp = np.full((2, N), -np.inf)
        back = np.zeros((2, N), dtype=int)

        # initialization
        dp[:, 0] = logpi + emis[:, 0]

        # recursion using trans_log[t]
        for t in range(1, N):
            logA_t = trans_log[t]      # shape (2,2)
            for s in range(2):         # current state at time t
                # compute candidate scores from both previous states
                prev_scores = dp[:, t-1] + logA_t[:, s]
                best_prev = np.argmax(prev_scores)
                dp[s, t] = prev_scores[best_prev] + emis[s, t]
                back[s, t] = best_prev

        # backtrack
        path = np.zeros(N, dtype=int)
        path[-1] = np.argmax(dp[:, -1])
        for t in range(N-2, -1, -1):
            path[t] = back[path[t+1], t+1]

        paths.append(path)

    return paths

def find_inbred_segments(path, positions):
    """
    Input:
        path: array (N,) of states for ONE individual (0=inbred, 1=outbred)
        positions: array (N,) of genomic positions

    Output:
        list of (start_pos, end_pos)
    """
    segments = []
    N = len(path)

    in_seg = False
    start_pos = None

    for t in range(N):
        if path[t] == 0 and not in_seg:
            # entering inbred segment
            in_seg = True
            start_pos = positions[t]

        elif path[t] == 1 and in_seg:
            # leaving segment
            end_pos = positions[t-1]
            segments.append((start_pos, end_pos))
            in_seg = False

    # if we end inside a segment, close it
    if in_seg:
        segments.append((start_pos, positions[-1]))

    return segments


def main():
    if len(sys.argv) != 2:
        print("Usage: python FirstName_LastName_hmm.py input.vcf")
        sys.exit(1)

    vcf_path = sys.argv[1]

    # 1. Load VCF
    positions, ref, alt, genotypes, p, q, sample_names = load_vcf(vcf_path)

    # 2. Emissions
    obs, emissions = compute_emissions(genotypes, p, q)

    ### DEBUGGING ###
    # ----------------- DEBUG DIAGNOSTICS -----------------
    def diagnostic_print(positions, p, q, emissions, genotypes, sample_names, inspect_inds=None, max_rows=50):
        """
        Print per-site and per-interval diagnostics to explain Viterbi behavior.
        - positions: (N,)
        - p,q: (N,)
        - emissions: (K,2,N)
        - genotypes: (N,K)
        - sample_names: list length K
        - inspect_inds: list of individual indices to print per-site emissions and final path later
        """
        if inspect_inds is None:
            inspect_inds = [0, 1] if len(sample_names) >= 2 else [0]

        N = len(positions)
        print("\n--- DIAGNOSTIC: per-site p/q and per-interval switch probs (first rows) ---")
        print("idx\tpos\td\tp\tq\tp_out->in\t-p_ln(p_out->in)\tdelta_hom")
        for t in range(min(N, max_rows)):
            d = positions[t] - positions[t-1] if t > 0 else 0
            # per-interval p_switch for out->in and in->out
            p_switch_out_in = 1.0 - (1.0 - P_OI)**(d if d>0 else 1)
            p_switch_in_out = 1.0 - (1.0 - P_IO)**(d if d>0 else 1)
            # avoid log(0)
            psi = max(p_switch_out_in, 1e-300)
            penalty = -np.log(psi)
            # per-site delta (hom): ln( (1-e)/(1-2pq) ) — advantage of inbred on homozygote
            denom = max(1.0 - 2.0 * p[t] * q[t], 1e-12)
            delta_hom = np.log((1.0 - ERROR_RATE) / denom)
            print(f"{t}\t{positions[t]}\t{d}\t{p[t]:.4f}\t{q[t]:.4f}\t{p_switch_out_in:.3e}\t{penalty:.3f}\t{delta_hom:.3f}")

        # Print per-individual emission probs (first block) as sanity check
        K = emissions.shape[0]
        print("\n--- Per-individual emissions for first 20 sites (Inbred / Outbred) ---")
        header = "pos\t" + "\t".join([f"{name}_I/{name}_O" for name in sample_names[:min(K,10)]])
        print(header)
        for t in range(min(N, 20)):
            rowvals = []
            for i in range(min(K, 10)):
                e_in = emissions[i, 0, t]
                e_out = emissions[i, 1, t]
                rowvals.append(f"{e_in:.3f}/{e_out:.3f}")
            print(f"{positions[t]}\t" + "\t".join(rowvals))

        # Quick check: how many consecutive homozygous sites are required (approx) to overcome penalty
        # using median p,q for block
        avg_p = np.median(p[:min(N,200)])  # just an example region
        avg_q = 1.0 - avg_p
        approx_delta = np.log((1.0 - ERROR_RATE) / max(1.0 - 2.0 * avg_p * avg_q, 1e-12))
        # Use mean spacing
        if N > 1:
            mean_d = np.mean(np.diff(positions))
        else:
            mean_d = 1
        p_switch_mean = 1.0 - (1.0 - P_OI)**max(1,int(mean_d))
        penalty_mean = -np.log(max(p_switch_mean, 1e-300))
        approx_N = penalty_mean / approx_delta if approx_delta>0 else np.inf
        print(f"\nApprox median p across first block: {avg_p:.3f}, mean spacing d ≈ {mean_d:.1f}")
        print(f"Approx per-interval penalty (out->in) ≈ {penalty_mean:.3f}, approx delta per-hom-site ≈ {approx_delta:.3f}")
        print(f"-> approx consecutive hom sites needed ≈ {approx_N:.1f} (so genomic span ≈ {approx_N*mean_d:.0f} bp)\n")

        return

    # run diagnostics
    # diagnostic_print(positions, p, q, emissions, genotypes, sample_names)
    # ----------------- END DIAGNOSTIC -----------------


    # 3. Viterbi for all individuals
    state_paths = run_viterbi(emissions, positions)   # list of K arrays
    # Debugging
    # state_paths = run_viterbi(emissions, positions, r_IO=1e-3, r_OI=1e-3)
    K = len(state_paths)

    # 4. Print header
    print("individual\tstart_position\tstop_position")

    # 5. For each individual, extract segments and print
    for i in range(K):
        # print(f"{sample_names[i]} Viterbi path: {state_paths[i]}")
        indiv_name = sample_names[i]

        path = state_paths[i]

        segs = find_inbred_segments(path, positions)

        for (start, stop) in segs:
            print(f"{indiv_name}\t{start}\t{stop}")


def main_debug():
    if len(sys.argv) != 2:
        print("Usage: python hw7.py input.vcf")
        sys.exit(1)

    vcf_path = sys.argv[1]

    # 1. Load VCF
    positions, ref, alt, genotypes, p, q, sample_names = load_vcf(vcf_path)

    print("\n--- Loaded VCF ---")
    print(f"Positions: {positions}")
    print(f"REF alleles: {ref}")
    print(f"ALT alleles: {alt}")
    print(f"Genotypes:\n{genotypes}")
    print(f"Allele frequencies p: {p}")
    print(f"Allele frequencies q: {q}")
    print(f"Individuals: {sample_names}\n")

    # 2. Emissions
    obs, emissions = compute_emissions(genotypes, p, q)

    print("--- Observation matrix (0=hom,1=het) ---")
    print(obs.T)  # shape (N,K) transposed for readability

    print("\n--- Emission probabilities ---")
    K, _, N = emissions.shape
    for i in range(K):
        print(f"\nIndividual {sample_names[i]}:")
        for state in range(2):
            state_name = "Inbred" if state==0 else "Outbred"
            print(f"  {state_name}: {emissions[i, state, :]}")

    # 3. Run Viterbi
    # state_paths = run_viterbi(emissions, positions)
    # for debugging
    state_paths = run_viterbi(emissions, positions, r_IO=0.001, r_OI=0.001)


    print("\n--- Viterbi paths (0=inbred,1=outbred) ---")
    for i, path in enumerate(state_paths):
        print(f"{sample_names[i]}: {path}")

    # 4. Print inbred segments
    print("\n--- Inbred segments ---")
    print("individual\tstart_position\tstop_position")
    for i, path in enumerate(state_paths):
        segs = find_inbred_segments(path, positions)
        for (start, stop) in segs:
            print(f"{sample_names[i]}\t{start}\t{stop}")
# OKAY SO: ALGORITHM IS GOOD, JUST THAT PATHS ARE NOT WORKING, TRANSITION PROBAILITIES ARE SO SMALL, SO AT SMALL SCALES
# NOT GETTING ANY INBRED REGIONS!, MAYBE WITH LARGER TRANSITION PROBS AND GENOMIC REGIONS INBRED REGIONS WILL ARISE?
if __name__ == "__main__":
    main()
    # main_debug()

'''
def viterbi_single(emissions_i, trans, init):
    """
    Run Viterbi for ONE individual.

    Parameters
    ----------
    emissions_i : np.ndarray, shape (2, N)
        emissions_i[state, t] = P(observation_t | state)
    trans : np.ndarray, shape (2, 2)
        transition matrix
    init : np.ndarray, shape (2,)
        initial state probabilities
    
    Returns
    -------
    path : np.ndarray, shape (N,)
        Most likely sequence of states (0=inbred, 1=outbred)
    """
    states = 2
    N = emissions_i.shape[1]

    # work in log space
    log_emit = np.log(emissions_i)
    log_trans = np.log(trans)
    log_init = np.log(init)

    dp = np.zeros((states, N))   # dp[state, t]
    back = np.zeros((states, N), dtype=int)

    # initialization
    dp[:, 0] = log_init + log_emit[:, 0]

    # DP recursion
    for t in range(1, N):
        for s in range(states):
            probs = dp[:, t-1] + log_trans[:, s]
            best_prev = np.argmax(probs)
            dp[s, t] = probs[best_prev] + log_emit[s, t]
            back[s, t] = best_prev

    # termination
    last_state = np.argmax(dp[:, -1])

    # backtrack
    path = np.zeros(N, dtype=int)
    path[-1] = last_state
    for t in reversed(range(1, N)):
        path[t-1] = back[path[t], t]

    return path

def run_viterbi_all(emissions, positions):
    """
    Run Viterbi for all K individuals.

    emissions : (K, 2, N)
    positions : (N,)
    """
    K, _, N = emissions.shape

    # Transition matrix: small switching
    trans = np.array([
        [0.999, 0.001],
        [0.001, 0.999]
    ])

    init = np.array([0.5, 0.5])

    all_paths = []
    for i in range(K):
        path = viterbi_single(emissions[i], trans, init)
        all_paths.append(path)

    return all_paths

def test_full_pipeline():
    print("=== FULL VITERBI TEST ===")

    positions, ref, alt, genotypes, p, q = load_vcf("test.vcf")

    # compute emissions
    obs, emissions = compute_emissions(genotypes, p, q)

    # run viterbi
    paths = run_viterbi_all(emissions, positions)

    print("\nState paths:")
    for i, path in enumerate(paths):
        print(f"sample{i+1}:", path)

    print("\nExtracted segments:")
    print("individual\tstart_position\tstop_position")
    for i, path in enumerate(paths):
        indiv = f"sample{i+1}"
        segs = find_inbred_segments(path, positions)
        for s, e in segs:
            print(f"{indiv}\t{s}\t{e}")



def sanity_check_emissions_and_viterbi():
    """
    Small synthetic test: 6 sites for 1 individual.
    Pattern: 0,0,1,1,0,0 should produce an inbred→outbred→inbred state path.
    """

    # Fake genotypes (N=6, K=1)
    genos = np.array([
        [0],
        [0],
        [1],
        [1],
        [0],
        [0]
    ])

    # Allele frequencies per site
    p = np.array([0.9, 0.9, 0.5, 0.5, 0.9, 0.9])
    q = 1 - p

    # Fake positions (required by your Viterbi wrapper)
    positions = np.array([1, 2, 3, 4, 5, 6])

    # Compute emissions
    obs, emissions = compute_emissions(genos, p, q)

    # Use your simple Viterbi
    paths = run_viterbi_all(emissions, positions)

    print("\n=== SANITY CHECK ===")
    print("Observations:", obs.flatten().tolist())
    print("Viterbi path:", paths[0].tolist())

    print("\nExpected:")
    print("Observations: [0, 0, 1, 1, 0, 0]")
    print("Viterbi path: [0, 0, 1, 1, 0, 0]  # inbred → outbred → inbred")
'''

