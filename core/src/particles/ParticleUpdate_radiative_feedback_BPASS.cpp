#include "ParticleUpdate_base.h"
#include "utils/units/Units.h"
#include "utils/misc/Dyablo_assert.h"
#include "ForeachParticle.h"
#include "utils/config/rad_groups.h"
#include "utils/io/HDF5ViewReader.h"
#include "user_data/FieldAccessor.h"
#include "user_data/ParticleAccessor.h"

#include <Kokkos_Core.hpp>

namespace dyablo {

namespace {

// Physical constants used to convert spectra to photon rates
constexpr real_t HC_ERG_A = (Units::HPLANCK() * Units::SPEEDOFLIGHT()).convert_to(Units::erg() * Units::angstrom());

// Energy range covered by the reduced BPASS spectra produced by
// BPASS_reduction.py. Bin edges given in the .ini file must lie inside
// this range for now, could be relaxed later.
constexpr real_t BPASS_E_MIN_EV = 5.6;
constexpr real_t BPASS_E_MAX_EV = 500.0;

} // anonymous namespace

class ParticleUpdate_radiative_feedback_BPASS : public ParticleUpdate {
private:
  using SpawnRatePerMass = decltype( 1/(Units::s() * Units::kg()) );
  using EnergyRatePerMass = decltype( Units::erg() / (Units::s() * Units::kg()));

public:
  using pos_t = Kokkos::Array<real_t, 3>;

  // BPASS lookup-table dimensions (must match BPASS_reduction.py output).
  static constexpr int N_METALS = 13;
  static constexpr int N_AGES   = 51;
  // Age grid is LOG_AGE_MIN + LOG_AGE_STEP * i
  static constexpr real_t LOG_AGE_MIN  = 6.0;
  static constexpr real_t LOG_AGE_STEP = 0.1;
  // Wavelength grid of the reduced spectra (1 Å spacing, 24..2214 Å).
  static constexpr int N_WVLS = 2191;

  ParticleUpdate_radiative_feedback_BPASS(
    ConfigMap& configMap,
    ForeachCell& foreach_cell,
    Timers& timers)
  : foreach_cell          ( foreach_cell ),
    foreach_particle      ( foreach_cell.get_amr_mesh(), configMap ),
    timers                ( timers ),
    particle_array_name   ( configMap.getValue<std::string>("star_feedback", "array_name") ),
    e_rad_fields           ( get_e_rad_fields(configMap) ),
    N_rad_fields           ( get_N_rad_fields(configMap) ),
    n_groups              ( e_rad_fields.size() ),
    bpass_data_path       ( configMap.getValue<std::string>(
                            "star_feedback", "bpass_data_path",
                            "/data/anatole/BPASS") ),
    cosmology             ( configMap.getValue<bool>("cosmology", "active", false) ),
    photon_E_rates          ( "BPASS_photon_E_rates",
                            N_METALS, N_AGES, n_groups > 0 ? n_groups : 1 ),
    photon_N_rates          ( "BPASS_photon_N_rates",
                            N_METALS, N_AGES, n_groups > 0 ? n_groups : 1 )
  {
    DYABLO_ASSERT_HOST_RELEASE(n_groups > 0,
      "ParticleUpdate_radiative_feedback_BPASS: rad/update must list at least one radiation updater");
    DYABLO_ASSERT_HOST_RELEASE((n_groups == int(N_rad_fields.size())) || N_rad_fields.empty(),
      "ParticleUpdate_radiative_feedback_BPASS: N/E radiation fields should have matching length");

    // Read each group's RT bin edges from its [rad:<uid>] section
    // TODO: This is very similar in structure to get_e_rad_fields(), perhaps move it to radiative_feedback_groups.h?
    auto [bin_lo_eV, bin_hi_eV] = get_rad_energy_ranges_eV(configMap);

    for (int g = 0; g < n_groups; ++g) {
      DYABLO_ASSERT_HOST_RELEASE(
        bin_lo_eV[g] >= BPASS_E_MIN_EV,
        "ParticleUpdate_radiative_feedback_BPASS: " << e_rad_fields[g]
          << " energy_range lower bound " << bin_lo_eV[g] << " eV is below the BPASS lower bound of "
          << BPASS_E_MIN_EV << " eV");
      DYABLO_ASSERT_HOST_RELEASE(
        bin_hi_eV[g] <= BPASS_E_MAX_EV,
        "ParticleUpdate_radiative_feedback_BPASS: " << e_rad_fields[g]
          << " energy_range upper bound " << bin_hi_eV[g] << " eV is above the BPASS upper bound of "
          << BPASS_E_MAX_EV << " eV");
      DYABLO_ASSERT_HOST_RELEASE(
        bin_lo_eV[g] < bin_hi_eV[g],
        "ParticleUpdate_radiative_feedback_BPASS: " << e_rad_fields[g]
          << " energy_range lower bound must be strictly less than its upper bound");
    }

    // BPASS metallicity tags (must match the naming scheme used by BPASS_reduction.py).
    static const char* METAL_NAMES[N_METALS] = {
      "zem5", "zem4", "z001", "z002", "z003", "z004",
      "z006", "z008", "z010", "z014", "z020", "z030", "z040"
    };

    // Reduced wavelength grid: [24, 2214] Å (integer values)
    const int wvl_lo = static_cast<int>(HC_EV_A / BPASS_E_MAX_EV); // 24
    const int wvl_hi = wvl_lo + N_WVLS - 1;                        // 2214

    // Load each metallicity's spectrum and integrate into the user's bins
    // The file holds one (wavelength, age) dataset per metallicity tag
    const std::string fname = bpass_data_path + "/reduced_spectra-bin-imf_300.C3K.a+00.5.6to500eV.h5";
    HDF5ViewReader reader(fname);
    auto photon_N_rates_h = Kokkos::create_mirror_view(photon_N_rates);
    auto photon_E_rates_h = Kokkos::create_mirror_view(photon_E_rates);
    std::vector<real_t> spec(N_WVLS);
    for (int im = 0; im < N_METALS; ++im) {
      auto data = reader.read_dataset<Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>>(METAL_NAMES[im]);
      DYABLO_ASSERT_HOST_RELEASE(
        data.extent(0) == static_cast<size_t>(N_WVLS) &&
        data.extent(1) == static_cast<size_t>(N_AGES),
        "ParticleUpdate_radiative_feedback_BPASS: unexpected shape ("
          << data.extent(0) << "," << data.extent(1) << ") for " << METAL_NAMES[im] << " in " << fname
          << ", expected (" << N_WVLS << "," << N_AGES << ")");

      for (int ia = 0; ia < N_AGES; ++ia) {
        // L_λ [erg/s/Å] -> photon spectrum L_λ λ / hc [photons/s/Å] (per solar mass)
        for (int i = 0; i < N_WVLS; ++i)
          spec[i] = data(i, ia) * (wvl_lo + i) / HC_ERG_A;

        // Compute photon number injection rates
        std::vector<real_t> rates = integrate_spectrum_over_rad_groups(
          spec, wvl_lo, wvl_hi, true, bin_lo_eV, bin_hi_eV);
        for (int g = 0; g < n_groups; ++g)
          photon_N_rates_h(im, ia, g) = rates[g];

        // Compute photon energy injection rate
        for (int i = 0; i < N_WVLS; ++i)
          spec[i] = data(i, ia);
        rates = integrate_spectrum_over_rad_groups(
          spec, wvl_lo, wvl_hi, true, bin_lo_eV, bin_hi_eV);

        for (int g = 0; g < n_groups; ++g)
          photon_E_rates_h(im, ia, g) = rates[g];
      }
    }
    Kokkos::deep_copy(photon_N_rates, photon_N_rates_h);
    Kokkos::deep_copy(photon_E_rates, photon_E_rates_h);
  }

  ~ParticleUpdate_radiative_feedback_BPASS() {}

  void update(UserData& U, ScalarSimulationData& scalar_data)
  {
    const real_t aexp = scalar_data.get<real_t>("aexp");
    const real_t dt   = scalar_data.get<real_t>("dt");

    // Same time as the birth_time of star particles : physical time, in code units
    const real_t t = cosmology ? scalar_data.get<real_t>("time_physical")
                               : scalar_data.get<real_t>("time");

    const real_t code_time_yr = Units::code_units().getUnit<Units::Time>().convert_to(Units::yr());

    // Converts photons/s/Msun to photons/time/mass in (supercomoving) code units
    const real_t number_rate_to_code = Units::physical_to_supercomoving<SpawnRatePerMass>(
      Units::constant_to_code_units( 1/(Units::s() * Units::solar_mass()) ),
      aexp
    );
    const real_t energy_rate_to_code = Units::physical_to_supercomoving<EnergyRatePerMass>(
      Units::constant_to_code_units( Units::erg()/(Units::s() * Units::solar_mass()) ),
      aexp
    );

    enum VarIndex_particle {
      IBIRTHMASS, IBIRTH, IMETAL,
    };

    timers.get("ParticleUpdate_radiative_feedback_BPASS").start();

    if( !U.has_ParticleArray( particle_array_name ) )
    {
      timers.get("ParticleUpdate_radiative_feedback_BPASS").stop();
      return;
    }

    std::vector<UserData::FieldAccessor_FieldInfo> Eout_infos;
    for (int g = 0; g < n_groups; ++g)
      Eout_infos.push_back({e_rad_fields[g], g});
    std::vector<UserData::FieldAccessor_FieldInfo> Nout_infos;
    for (int g = 0; g < n_groups; ++g)
      Nout_infos.push_back({N_rad_fields[g], g});

    DYABLO_ASSERT_HOST_RELEASE(
      U.has_ParticleAttribute(particle_array_name, "birth_mass") &&
      U.has_ParticleAttribute(particle_array_name, "metallicity"),
      "ParticleUpdate_radiative_feedback_BPASS requires 'birth_mass' and 'metallicity' particle attributes"
    );
    std::vector<UserData::ParticleAccessor_AttributeInfo> pinfos = {
      {"birth_mass",  IBIRTHMASS},
      {"birth_time",  IBIRTH},
      {"metallicity", IMETAL},
    };

    auto Ppos  = U.getParticleArray(particle_array_name);
    auto Pdata = U.getParticleAccessor(particle_array_name, pinfos);
    auto Eout  = U.getAccessor(Eout_infos);
    auto Nout  = U.getAccessor(Nout_infos);

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    auto photon_E_rates_l = this->photon_E_rates;
    auto photon_N_rates_l = this->photon_N_rates;
    const int n_groups_l = this->n_groups;

    foreach_particle.foreach_particle(
      "particles_update_radiative_feedback_BPASS", Ppos,
      KOKKOS_LAMBDA(const ForeachParticle::ParticleIndex& iPart)
    {
      // BPASS metallicity grid
      const real_t metal_grid[N_METALS] = {
        1e-5, 1e-4, 1e-3, 2e-3, 3e-3, 4e-3,
        6e-3, 8e-3, 1e-2, 1.4e-2, 2e-2, 3e-2, 4e-2
      };

      // Host cell
      pos_t part_pos = {Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ)};
      ForeachCell::CellIndex iCell = cells.getCellFromPos(part_pos);

      pos_t cell_size = cells.getCellSize(iCell);
      const real_t cell_volume = cell_size[IX] * cell_size[IY] * cell_size[IZ];

      const real_t age_phys_yr = (t - Pdata.at(iPart, IBIRTH)) * code_time_yr;

      const real_t birth_mass = Pdata.at(iPart, IBIRTHMASS);
      const real_t Z = Pdata.at(iPart, IMETAL);

      // Clip metallicity and age to the BPASS grid
      const real_t Z_clip = FMIN(FMAX(Z, metal_grid[0]), metal_grid[N_METALS - 1]);
      const real_t log_age = (age_phys_yr > 0) ? log10(age_phys_yr) : LOG_AGE_MIN;
      const real_t log_age_clip = FMIN(
        FMAX(log_age, LOG_AGE_MIN),
        LOG_AGE_MIN + LOG_AGE_STEP * (N_AGES - 1)
      );

      // Metallicity
      int im = 0;
      while (im < N_METALS - 2 && metal_grid[im + 1] < Z_clip) ++im;
      const real_t fz = (Z_clip - metal_grid[im]) / (metal_grid[im + 1] - metal_grid[im]);

      // log(Age)
      const real_t age_idx = (log_age_clip - LOG_AGE_MIN) / LOG_AGE_STEP;
      int ia = static_cast<int>(age_idx);
      if (ia >= N_AGES - 1) ia = N_AGES - 2;
      const real_t fa = age_idx - ia;

      // --- Bilinear interpolation in (Z, log(age)) ---
      const real_t dt_over_Vcell = dt / cell_volume;
      for (int g = 0; g < n_groups_l; ++g) {
        real_t r00 = photon_E_rates_l(im,     ia,     g);
        real_t r01 = photon_E_rates_l(im,     ia + 1, g);
        real_t r10 = photon_E_rates_l(im + 1, ia,     g);
        real_t r11 = photon_E_rates_l(im + 1, ia + 1, g);
        real_t rate_per_Msun =
          (1 - fz) * ((1 - fa) * r00 + fa * r01) +
                fz  * ((1 - fa) * r10 + fa * r11);

        real_t photon_rate = rate_per_Msun * energy_rate_to_code * birth_mass;

        // Multiple particles can land in the same cell
        Kokkos::atomic_add(
          &Eout.at(iCell, g),
          photon_rate * dt_over_Vcell
        );

        r00 = photon_N_rates_l(im,     ia,     g);
        r01 = photon_N_rates_l(im,     ia + 1, g);
        r10 = photon_N_rates_l(im + 1, ia,     g);
        r11 = photon_N_rates_l(im + 1, ia + 1, g);
        rate_per_Msun =
          (1 - fz) * ((1 - fa) * r00 + fa * r01) +
                fz  * ((1 - fa) * r10 + fa * r11);

        photon_rate = rate_per_Msun * number_rate_to_code * birth_mass;

        // Multiple particles can land in the same cell
        Kokkos::atomic_add(
          &Nout.at(iCell, g),
          photon_rate * dt_over_Vcell
        );
      }
    });

    timers.get("ParticleUpdate_radiative_feedback_BPASS").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;

  const std::string particle_array_name;
  const std::vector<std::string> e_rad_fields;
  const std::vector<std::string> N_rad_fields;
  const int n_groups;
  const std::string bpass_data_path;
  const bool cosmology;

  Kokkos::View<real_t***> photon_E_rates;  // [N_METALS][N_AGES][n_groups]
  Kokkos::View<real_t***> photon_N_rates;  // [N_METALS][N_AGES][n_groups]
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory,
                  dyablo::ParticleUpdate_radiative_feedback_BPASS,
                  "ParticleUpdate_radiative_feedback_BPASS")
