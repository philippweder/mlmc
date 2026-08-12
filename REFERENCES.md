# References

The methods implemented in this repository follow the multilevel Monte Carlo
literature listed below. We do not redistribute the papers themselves; each
entry links to the publisher's version of record via its DOI.

1. M. B. Giles. *Multilevel Monte Carlo path simulation.*
   **Operations Research**, 56(3):607–617, 2008.
   [doi:10.1287/opre.1070.0496](https://doi.org/10.1287/opre.1070.0496)

   Introduces the multilevel estimator and the complexity result that
   the cost of reaching accuracy `eps` for a Lipschitz payoff under an
   Euler–Maruyama discretisation drops from `O(eps^-3)` to
   `O(eps^-2 (log eps)^2)`.

2. K. A. Cliffe, M. B. Giles, R. Scheichl and A. L. Teckentrup.
   *Multilevel Monte Carlo methods and applications to elliptic PDEs with
   random coefficients.*
   **Computing and Visualization in Science**, 14(1):3–15, 2011.
   [doi:10.1007/s00791-011-0160-x](https://doi.org/10.1007/s00791-011-0160-x)

   States the multilevel complexity theorem in the `alpha`/`beta`/`gamma` form
   used here to select the number of levels and the per-level sample sizes.

3. M. B. Giles. *Multilevel Monte Carlo methods.*
   **Acta Numerica**, 24:259–328, 2015.
   [doi:10.1017/S096249291500001X](https://doi.org/10.1017/S096249291500001X)

   Survey of the method. The sample-size formulas in
   [`mlmc/core/helpers.py`](mlmc/core/helpers.py) follow the complexity theorem
   as stated in this article.
