import numpy as np
import math
import csv
def load_matches(path):
    matches = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            matches.append(row)

    return matches

def preprocess(matches):
    clean = []

    for row in matches:
    
        if row["HOME_TEAM_SCORE"] == "" or row["AWAY_TEAM_SCORE"] == "":
            continue

        if row["PENALTY_SHOOT_OUT"] != "0":
            continue

        match = {
            "home": row["HOME_TEAM"],
            "away": row["AWAY_TEAM"],
            "home_goals": int(row["HOME_TEAM_SCORE"]),
            "away_goals": int(row["AWAY_TEAM_SCORE"]),
            "season": row["SEASON"]
        }

        clean.append(match)

    return clean

def get_teams(matches):
    teams = set()

    for m in matches:
        teams.add(m["home"])
        teams.add(m["away"])

    return list(teams)

def train_test_split(matches):
    train = []
    test = []

    for m in matches:
        # to test my model on 2021 n 2022 data... 
        if "2021" in m["season"] or "2022" in m["season"]:
            test.append(m)
        else:
            train.append(m)

    return train, test

def expected_goals(home, away, attack, defense, home_adv, team_index):
    i = team_index[home]
    j = team_index[away]

    lam_home = np.exp(attack[i] - defense[j] + home_adv)
    lam_away = np.exp(attack[j] - defense[i])

    lam_home = max(lam_home, 1e-6)
    lam_away = max(lam_away, 1e-6)

    return lam_home, lam_away

#poisson distribution PDF [e^(-lambda)*lambda^k / k!]...

def poisson_prob(k, lam):
    return (lam**k) * np.exp(-lam) / math.factorial(k)

def match_outcome_probs(home, away, attack, defense, home_adv, team_index, max_goals=15):
    lam_home, lam_away = expected_goals(home, away, attack, defense, home_adv, team_index)

    p_home = 0.0
    p_draw = 0.0
    p_away = 0.0

    for i in range(max_goals):
        for j in range(max_goals):
            p = poisson_prob(i, lam_home) * poisson_prob(j, lam_away)

            if i > j:
                p_home += p
            elif i == j:
                p_draw += p
            else:
                p_away += p

    return p_home, p_draw, p_away

def log_likelihood(matches, attack, defense, home_adv, team_index):
    total = 0.0

    for m in matches:
        lam_home, lam_away = expected_goals(
            m["home"], m["away"], attack, defense, home_adv, team_index
        )

        hg = m["home_goals"]
        ag = m["away_goals"]

        total += hg * math.log(lam_home) - lam_home - math.log(math.factorial(hg))
        total += ag * math.log(lam_away) - lam_away - math.log(math.factorial(ag))

    return total

def pack_params(attack, defense, home_adv):
    return np.concatenate([attack, defense, [home_adv]])


def unpack_params(params, n):
    attack = params[:n]
    defense = params[n:2*n]
    home_adv = params[-1]
    return attack, defense, home_adv

def numerical_gradient(params, matches, n, team_index, eps=1e-5):
    grad = np.zeros_like(params)

    attack, defense, home_adv = unpack_params(params, n)
    base = log_likelihood(matches, attack, defense, home_adv, team_index)

    for i in range(len(params)):
        params_eps = params.copy()
        params_eps[i] += eps

        a, d, h = unpack_params(params_eps, n)
        val = log_likelihood(matches, a, d, h, team_index)

        grad[i] = (val - base) / eps

    return grad

def log_loss(matches, attack, defense, home_adv, team_index):
    loss = 0.0
    n = 0

    for m in matches:
        p_home, p_draw, p_away = match_outcome_probs(
            m["home"], m["away"], attack, defense, home_adv, team_index
        )

        # actual outcome
        if m["home_goals"] > m["away_goals"]:
            p = p_home
        elif m["home_goals"] == m["away_goals"]:
            p = p_draw
        else:
            p = p_away

        p = max(p, 1e-6)
        loss -= math.log(p)
        n += 1

    return loss / n

def fit(matches, teams, iterations=200, lr=0.001):
    n = len(teams)

    team_index = {team: i for i, team in enumerate(teams)}

    attack = np.zeros(n)
    defense = np.zeros(n)
    home_adv = 0.1

    params = pack_params(attack, defense, home_adv)

    for it in range(iterations):
        grad = numerical_gradient(params, matches, n, team_index)

        params += lr * grad

        # normalization....
        params[:n] -= np.mean(params[:n])
        params[n:2*n] -= np.mean(params[n:2*n])

        if it % 20 == 0:
            a, d, h = unpack_params(params, n)
            ll = log_likelihood(matches, a, d, h, team_index)
            print(f"Iter {it}, LL: {ll}")

    return unpack_params(params, n), team_index

def make_market(p):
    base = 0.015
    uncertainty = 0.05 * (1 - abs(p - 0.5))
    spread = base + uncertainty
    bid = max(p - spread/2, 0.001)
    ask = min(p + spread/2, 0.999)
    return bid, ask

def filter_test_matches(test_matches, team_index):
    filtered = []

    for m in test_matches:
        if m["home"] in team_index and m["away"] in team_index:
            filtered.append(m)

    return filtered

if __name__ == "__main__":
    
    matches_raw = load_matches("data/matches.csv")
    clean_matches = preprocess(matches_raw)

    train_matches, test_matches = train_test_split(clean_matches)

    teams = get_teams(train_matches)

    print("Fitting model on TRAIN data...")
    (attack, defense, home_adv), team_index = fit(train_matches, teams)

    test_matches = filter_test_matches(test_matches, team_index)
    
    # MarketOutput..
    print("\nMODEL PREDICTIONS & MARKET QUOTES")
    for i in range(min(5, len(clean_matches))):
        m = clean_matches[i]
        p_home, p_draw, p_away = match_outcome_probs(
            m["home"], m["away"], attack, defense, home_adv, team_index
        )
        bid, ask = make_market(p_home)
        print(f"\nMatch: {m['home']} (Home) vs {m['away']} (Away)")

        print(f"  P({m['home']} Win): {p_home:.3f}")
        print(f"  P(Draw): {p_draw:.3f}")
        print(f"  P({m['away']} Win): {p_away:.3f}")

        print(f"  Market Quote ({m['home']} Win):")
        print(f"    Bid: {bid:.3f} | Ask: {ask:.3f}")

    # Performance...
    train_loss = log_loss(train_matches, attack, defense, home_adv, team_index)
    test_loss = log_loss(test_matches, attack, defense, home_adv, team_index)

    baseline = -math.log(1/3)

    print(f"\nTrain Log Loss: {train_loss:.4f}")
    print(f"Test Log Loss:  {test_loss:.4f}")
    print(f"Baseline (Random): {baseline:.4f}")
