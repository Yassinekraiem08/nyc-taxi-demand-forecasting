# tiny examples for the LP that you can check by hand.
# 2 zones, 1 mile apart. zone A has 3 free cars and needs 1. zone B has 0 cars and needs 2.
import numpy as np

from src.repositioning.lp import operational_score, solve_hour

COST = np.array([[0.0, 1.0], [1.0, 0.0]])


def test_moves_cars_when_a_ride_is_worth_more_than_the_drive():
    # rho = 5 > 1 mile, so moving is worth it
    x, u, status = solve_hour([1, 2], [3, 0], COST, rho=5)
    assert status == "optimal"
    assert np.isclose(x[0, 1], 2)   # 2 cars go A -> B
    assert np.isclose(u.sum(), 0)   # nobody is left without a car


def test_does_not_move_when_the_drive_costs_more_than_a_ride():
    # rho = 0.5 < 1 mile, so moving costs more than it saves
    x, u, _ = solve_hour([1, 2], [3, 0], COST, rho=0.5)
    assert np.isclose(x[0, 1], 0)   # nothing moves
    assert np.isclose(u[1], 2)      # B's 2 rides are given up


def test_plan_is_judged_with_real_demand():
    # plan made with predicted demand (A=1, B=2), but really A=2 and B=1 happened
    x, _, _ = solve_hour([1, 2], [3, 0], COST, rho=5)
    s = operational_score(x, [3, 0], actual=[2, 1], cost=COST, rho=5)
    # after the moves A has 1 car, B has 2 -> served 1 in A + 1 in B, 1 ride in A missed
    assert s["served"] == 2 and s["unmet"] == 1 and s["empty_miles"] == 2
