# Simulation model

Run `python run.py four`. The 4-element experiment uses seed 2026, six BS antennas, four users and unit-modulus reflection. Bit 0 gives phase 0 and bit 1 gives π. There is no direct link. The BS–IRS and IRS–user distances are 25 and 10 m, with exponents 2.2 and 2.8. Both Rician factors are 1 in linear units. Noise power is −117 dBm.

The reference gain of −30 dB at one meter and half-wavelength uniform linear arrays are modeling choices. The BS–IRS link uses broadside steering. User angles include both endpoints of a semicircle. Scattering terms are independent complex Gaussians.

The effective channel is U diag(v) F divided by the noise standard deviation. The fixed-phase solver uses uplink duality and checks downlink SINRs and the power gap. Global sign reversal preserves power. The random-phase baseline averages all phase representatives with reoptimized beamforming.

In curve.csv, the first power pair averages watts before conversion to dBm. The second averages dBm directly. In channels10.npz, W is indexed by sample, configuration, antenna and user. The first sample is independently checked with CVXPY in example.csv. The paper's alternating optimization baseline is outside the scope of this experiment.
