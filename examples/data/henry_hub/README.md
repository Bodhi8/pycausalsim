# Data for the Henry Hub example

`storage.csv` is included: Lower 48 working gas in underground storage, monthly, in MMcf, from the
U.S. Energy Information Administration (EIA).

The price files are not included. EIA publishes them, but credits the futures prices to NYMEX and the
spot price to Refinitiv, an LSEG business. The forecast runs without them. To estimate the
coefficients yourself and run the backtest, copy these monthly tables from EIA and check the terms
that apply to your use:

| File | Series | Page |
| --- | --- | --- |
| `spot.csv` | Henry Hub spot price, $/MMBtu | https://www.eia.gov/dnav/ng/hist/rngwhhdm.htm |
| `c1.csv` | Futures Contract 1, $/MMBtu | https://www.eia.gov/dnav/ng/hist/rngc1m.htm |
| `c2.csv` | Futures Contract 2, $/MMBtu | https://www.eia.gov/dnav/ng/hist/rngc2m.htm |
| `c3.csv` | Futures Contract 3, $/MMBtu | https://www.eia.gov/dnav/ng/hist/rngc3m.htm |
| `c4.csv` | Futures Contract 4, $/MMBtu | https://www.eia.gov/dnav/ng/hist/rngc4m.htm |

Each file has one row per year, with the header
`year,jan,feb,mar,apr,may,jun,jul,aug,sep,oct,nov,dec`. Leave missing months empty.
