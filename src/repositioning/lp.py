# Section 5 - the repositioning LP (the one from the project brief), solved for one hour.
#
# min   sum over i,z of c[i,z] * x[i,z]  +  rho * sum over z of u[z]
# s.t.  sum over z of x[i,z]        <= s[i]   for every zone i  (can't send more cars than i has)
#       sum over i of x[i,z] + u[z] >= d[z]   for every zone z  (cars coming in + unmet >= demand)
#       x, u >= 0
#
# x[i,z] = how many cars we send from zone i to zone z (x[i,i] = cars that just stay)
# u[z]   = predicted rides in zone z that won't get a car (unmet demand)
# s[i]   = free cars in zone i right now (supply)
# d[z]   = predicted pickups in zone z for the next hour (demand)
# c[i,z] = miles to drive an empty car from i to z (c[i,i] = 0)
# rho    = how bad one unmet ride is, in miles. rho = 5 means "I'd drive an empty car
#          up to 5 miles to catch one ride". A car only moves if c[i,z] < rho.

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack


def solve_hour(demand, supply, cost, rho):
    # demand, supply: one number per zone (263 of them). cost: 263 x 263 miles table.
    demand = np.asarray(demand, float)
    supply = np.asarray(supply, float)
    n = len(demand)

    # zones with no cars AND no demand can't do anything, so we leave them out.
    # this makes the LP way smaller (and faster) without changing the answer.
    src = np.flatnonzero(supply > 0)      # zones that have cars to send
    dst = np.flatnonzero(demand > 0)      # zones that need cars

    # empty answer to start with: nobody moves, nothing unmet
    x = np.zeros((n, n))
    u = np.zeros(n)
    if len(dst) == 0:                     # no demand anywhere -> nothing to do
        return x, u, "nothing to do"
    if len(src) == 0:                     # no cars anywhere -> all demand is unmet
        u[dst] = demand[dst]
        return x, u, "no cars"

    a, b = len(src), len(dst)
    nx = a * b                            # number of x variables (one per from-to pair)

    # the variables are stacked in one long vector: [x for every (i,z) pair, then u for every z]
    # objective: cost of each move, then rho for each unmet ride
    obj = np.concatenate([cost[np.ix_(src, dst)].ravel(), np.full(b, rho)])

    # which "from" zone and which "to" zone each x variable belongs to
    row_i = np.repeat(np.arange(a), b)
    col_z = np.tile(np.arange(b), a)
    k = np.arange(nx)

    # supply constraints: for each i, add up its x's and keep it <= s[i]
    A_sup = coo_matrix((np.ones(nx), (row_i, k)), shape=(a, nx + b))

    # demand constraints: x's into z + u[z] >= d[z].
    # linprog only takes "<=", so we multiply both sides by -1:  -(x's + u) <= -d
    A_dem = coo_matrix(
        (-np.ones(nx + b), (np.r_[col_z, np.arange(b)], np.r_[k, nx + np.arange(b)])),
        shape=(b, nx + b),
    )

    # solve it. HiGHS is the LP solver that comes with scipy. bounds=(0, None) is x, u >= 0
    res = linprog(
        obj,
        A_ub=vstack([A_sup, A_dem]).tocsr(),
        b_ub=np.r_[supply[src], -demand[dst]],
        bounds=(0, None),
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(res.message)

    # put the answer back into full 263 x 263 / 263 shapes
    x[np.ix_(src, dst)] = res.x[:nx].reshape(a, b)
    u[dst] = res.x[nx:]
    return x, u, "optimal"


def cars_after_moves(x, supply):
    # cars in each zone after the plan = cars that arrived there (column sums, includes the
    # ones that stayed) + cars the plan didn't use at all (they just sit where they were)
    supply = np.asarray(supply, float)
    unused = supply - x.sum(axis=1)
    return x.sum(axis=0) + np.maximum(unused, 0)


def operational_score(x, supply, actual, cost, rho):
    # here we check the plan against what REALLY happened (the real pickups).
    # one car can do one ride in the hour, so in each zone: served = min(cars there, real rides)
    cars = cars_after_moves(x, supply)
    actual = np.asarray(actual, float)
    served = np.minimum(cars, actual)
    unmet = float((actual - served).sum())

    # empty miles = every car we moved times how far it went (staying = 0 miles)
    moved = x.copy()
    np.fill_diagonal(moved, 0)
    empty_miles = float((cost * moved).sum())

    return {
        "rides": float(actual.sum()),
        "served": float(served.sum()),
        "unmet": unmet,
        "service_rate": float(served.sum() / max(actual.sum(), 1)),
        "cars_moved": float(moved.sum()),
        "empty_miles": empty_miles,
        # same objective as the LP, but with real demand instead of predicted
        "total_cost": empty_miles + rho * unmet,
    }
