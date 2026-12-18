#include "ParticleUpdate_base.h"
#include "utils/units/Units.h"
#include "utils/misc/Dyablo_assert.h"
#include "ForeachParticle.h"
#include "utils/config/rad_groups.h"
#include "user_data/FieldAccessor.h"

#include <Kokkos_Core.hpp>

namespace dyablo {

/**
 * @brief Photon injection by star particles at a constant rate per particle,
 * evenly split between the radiation groups listed in rad/update
 */
class ParticleUpdate_radiative_feedback : public ParticleUpdate {
private:
  using SpawnRate = decltype( 1/Units::s() );

public:
  using pos_t = Kokkos::Array<real_t, 3>;

  ParticleUpdate_radiative_feedback(
    ConfigMap& configMap,
    ForeachCell& foreach_cell,
    Timers& timers)
  : foreach_cell          ( foreach_cell ),
    foreach_particle      ( foreach_cell.get_amr_mesh(), configMap ),
    timers                ( timers ),
    particle_array_name   ( configMap.getValue<std::string>("star_feedback", "array_name") ),
    e_rad_fields          ( get_e_rad_fields(configMap) ),
    N_rad_fields          ( get_N_rad_fields(configMap) ),
    photon_rate_physical  ( configMap.getValue_in_code_unit<SpawnRate>("star_feedback", "photon_rate", "1e49 /s") ),
    mean_photon_energy    ( configMap.getValue<std::vector<real_t>>("star_feedback", "mean_photon_energy", {}))
  {
    const size_t n_groups = e_rad_fields.size();
    DYABLO_ASSERT_HOST_RELEASE(n_groups > 0,
      "ParticleUpdate_radiative_feedback: rad/update must list at least one radiation updater");
    DYABLO_ASSERT_HOST_RELEASE((n_groups == N_rad_fields.size()) || N_rad_fields.empty(),
      "ParticleUpdate_radiative_feedback: N/E radiation fields should have matching length");
    DYABLO_ASSERT_HOST_RELEASE(mean_photon_energy.size() == N_rad_fields.size(),
      "You should provide one mean photon energy per radiation bin");

  }

  ~ParticleUpdate_radiative_feedback() {}

  void update(UserData& U, ScalarSimulationData& scalar_data)
  {
    timers.get("ParticleUpdate_radiative_feedback").start();

    if( !U.has_ParticleArray( particle_array_name ) )
    {
      timers.get("ParticleUpdate_radiative_feedback").stop();
      return;
    }

    const int n_groups = e_rad_fields.size();
    std::vector<UserData::FieldAccessor_FieldInfo> Uout_infos;
    for (int g = 0; g < n_groups; ++g)
      Uout_infos.push_back({e_rad_fields[g], g});
    bool has_N_rad = N_rad_fields.size() > 0;
    if (has_N_rad) {
      for (int g = 0; g < n_groups; ++g)
        Uout_infos.push_back({N_rad_fields[g], g});
    }

    // Get accessors
    auto Ppos = U.getParticleArray( particle_array_name );
    auto Uout = U.getAccessor( Uout_infos );

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    const real_t dt = scalar_data.get<real_t>("dt");
    const real_t aexp = scalar_data.get<real_t>("aexp");

    const real_t photon_rate_group =
      Units::physical_to_supercomoving<SpawnRate>(photon_rate_physical, aexp) / n_groups;
    Kokkos::View<real_t*> eps_group("mean_photon_energy", n_groups);
    {
      // Wrap vector into unmanaged view
      Kokkos::View<const real_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        eps_group_h(mean_photon_energy.data(), mean_photon_energy.size());

      // Copy back onto device
      Kokkos::deep_copy(eps_group, eps_group_h);
    }

    foreach_particle.foreach_particle( "particles_update_radiative_feedback", Ppos,
      KOKKOS_LAMBDA( const ForeachParticle::ParticleIndex& iPart )
    {
      pos_t part_pos = {Ppos.pos(iPart, IX), Ppos.pos(iPart, IY), Ppos.pos(iPart, IZ)};

      ForeachCell::CellIndex iCell = cells.getCellFromPos( part_pos );

      pos_t cell_size = cells.getCellSize( iCell );
      real_t cell_volume = cell_size[IX] * cell_size[IY] * cell_size[IZ];

      const real_t dN = photon_rate_group * dt / cell_volume;

      // Multiple particles can be in the same cell
      for (int g = 0; g < n_groups; ++g) {
        Kokkos::atomic_add(&Uout.at(iCell, g), dN);
        if (has_N_rad)
          Kokkos::atomic_add(&Uout.at(iCell, g), dN * eps_group(g));
      }
    });

    timers.get("ParticleUpdate_radiative_feedback").stop();
  }

private:
  ForeachCell& foreach_cell;
  ForeachParticle foreach_particle;
  Timers& timers;

  const std::string particle_array_name;
  const std::vector<std::string> e_rad_fields;
  const std::vector<std::string> N_rad_fields;
  const real_t photon_rate_physical;
  const std::vector<real_t> mean_photon_energy;
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::ParticleUpdateFactory,
                  dyablo::ParticleUpdate_radiative_feedback,
                  "ParticleUpdate_radiative_feedback")
