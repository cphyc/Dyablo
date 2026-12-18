#pragma once

#include "HyperbolicPolicy_base.h"

#include "states/State_Ops.h"
#include "HyperbolicPolicy_Slope.h"

namespace dyablo{

/**
 * @brief Structure holding conservative Radiative transfert variables
 **/
struct HyperbolicPolicy_RadSlopeState {
  enum VarIndex : dyablo::VarIndex
  {
    Ie_rad,
    IN_rad,
    Ifx_rad,
    Ify_rad,
    Ifz_rad
  };

  static std::vector<UserData::FieldAccessor::FieldInfo> getFieldsInfo()
  {
    return  { {"e_rad",     VarIndex::Ie_rad},
              {"N_rad",     VarIndex::IN_rad},
              {"fx_rad",   VarIndex::Ifx_rad},
              {"fy_rad",  VarIndex::Ify_rad},
              {"fz_rad",  VarIndex::Ifz_rad},
            };
  }

  real_t e_rad = 0;
  real_t N_rad = 0;
  real_t fx_rad = 0;
  real_t fy_rad = 0;
  real_t fz_rad = 0;
};

DECLARE_STATE_TYPE( HyperbolicPolicy_RadSlopeState, 5 );
DECLARE_STATE_GET( HyperbolicPolicy_RadSlopeState, 0, e_rad );
DECLARE_STATE_GET( HyperbolicPolicy_RadSlopeState, 1, N_rad );
DECLARE_STATE_GET( HyperbolicPolicy_RadSlopeState, 2, fx_rad );
DECLARE_STATE_GET( HyperbolicPolicy_RadSlopeState, 3, fy_rad );
DECLARE_STATE_GET( HyperbolicPolicy_RadSlopeState, 4, fz_rad );

struct HyperbolicPolicy_RadSlope_Params
{
  static HyperbolicPolicy_RadSlope_Params from_configmap(ConfigMap& configMap)
  {
    return {
      .ndim = configMap.getValue<int>("mesh", "ndim", 3),
      .c_rad = configMap.getValue_in_code_unit<Units::Velocity>("rad", "c_rad", "speedoflight"),
    };
  }

  int ndim;
  real_t c_rad;
};

class HyperbolicPolicy_State_RadSlope
{
private:
  int ndim;
  using CellIndex = ForeachCell::CellIndex;
  using FieldAccessor = UserData::FieldAccessor;
public:
  using PrimState = HyperbolicPolicy_RadSlopeState;
  using ConsState = HyperbolicPolicy_RadSlopeState;

  HyperbolicPolicy_State_RadSlope( const HyperbolicPolicy_RadSlope_Params& params )
  : ndim(params.ndim)
  {}

  using ConsVarIndex = ConsState::VarIndex;

  FieldAccessor getUin( UserData& U ) const
  {
    std::vector<FieldAccessor::FieldInfo> Uin_fieldinfo {
      {"e_rad",   ConsVarIndex::Ie_rad},
      {"N_rad",   ConsVarIndex::IN_rad},
      {"fx_rad",  ConsVarIndex::Ifx_rad},
      {"fy_rad",  ConsVarIndex::Ify_rad},
      {"fz_rad",  ConsVarIndex::Ifz_rad}
    };

    return U.getAccessor( Uin_fieldinfo );
  }

  FieldAccessor getUout( UserData& U ) const
  {
    std::vector<FieldAccessor::FieldInfo> Uout_fieldinfo {
      {"e_rad_next",   ConsVarIndex::Ie_rad},
      {"N_rad_next",   ConsVarIndex::IN_rad},
      {"fx_rad_next",  ConsVarIndex::Ifx_rad},
      {"fy_rad_next",  ConsVarIndex::Ify_rad},
      {"fz_rad_next",  ConsVarIndex::Ifz_rad}
    };
    return U.getAccessor( Uout_fieldinfo );
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  ConsState getConsState( const Array_t& U, const CellIndex& iCell ) const
  {
    ConsState u;
    u.e_rad  = U.at(iCell, ConsState::VarIndex::Ie_rad );
    u.N_rad  = U.at(iCell, ConsState::VarIndex::IN_rad );
    u.fx_rad = U.at(iCell, ConsState::VarIndex::Ifx_rad );
    u.fy_rad = U.at(iCell, ConsState::VarIndex::Ify_rad );
    u.fz_rad = (ndim == 3 ? U.at(iCell, ConsState::VarIndex::Ifz_rad ) : 0.0);
    return u;
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  void setConsState( const Array_t& U, const CellIndex& iCell, const ConsState& u ) const
  {
    U.at(iCell, ConsState::VarIndex::Ie_rad) = u.e_rad;
    U.at(iCell, ConsState::VarIndex::IN_rad) = u.N_rad;
    U.at(iCell, ConsState::VarIndex::Ifx_rad) = u.fx_rad;
    U.at(iCell, ConsState::VarIndex::Ify_rad) = u.fy_rad;
    if (ndim == 3)
      U.at(iCell, ConsState::VarIndex::Ifz_rad) = u.fz_rad;
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  void atomic_addConsState( const Array_t& U, const CellIndex& iCell, const ConsState& u ) const
  {
    Kokkos::atomic_add(&U.at(iCell, ConsState::VarIndex::Ie_rad), u.e_rad);
    Kokkos::atomic_add(&U.at(iCell, ConsState::VarIndex::IN_rad), u.N_rad);
    Kokkos::atomic_add(&U.at(iCell, ConsState::VarIndex::Ifx_rad), u.fx_rad);
    Kokkos::atomic_add(&U.at(iCell, ConsState::VarIndex::Ify_rad), u.fy_rad);
    if (ndim == 3)
      Kokkos::atomic_add(&U.at(iCell, ConsState::VarIndex::Ifz_rad), u.fz_rad);
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  PrimState getPrimState( const Array_t& Q, const CellIndex& iCell ) const
  {
    return getConsState( Q, iCell );
  }

  template < typename Array_t >
  KOKKOS_INLINE_FUNCTION
  void setPrimState( const Array_t& Q, const CellIndex& iCell, const PrimState& q ) const
  {
    return setConsState( Q, iCell, q );
  }

  KOKKOS_INLINE_FUNCTION
  PrimState consToPrim( const ConsState& U ) const
  {
    return U;
  }

  KOKKOS_INLINE_FUNCTION
  ConsState primToCons( const PrimState& Q ) const
  {
    return Q;
  }
};

class HyperbolicPolicy_RiemannSolver_RadSlope_M1
{
private:
  real_t c_rad;
  struct ScalarData_t
  {
    real_t aexp;
  } scalar_data;

public:
  using State = HyperbolicPolicy_State_RadSlope;
  using PrimState = State::PrimState;
  using ConsState = State::ConsState;

  HyperbolicPolicy_RiemannSolver_RadSlope_M1( const HyperbolicPolicy_RadSlope_Params& params, const ScalarSimulationData& scalar_data_dict )
  : c_rad(params.c_rad),
    scalar_data( {.aexp = scalar_data_dict.get<real_t>("aexp")} )
  {}

  KOKKOS_INLINE_FUNCTION
  ConsState riemann_solver( PrimState qL, PrimState qR, ComponentIndex3D dir ) const
  {
    qL = swapComponents(qL, dir);
    qR = swapComponents(qR, dir);
    real_t ctilde = Units::physical_to_supercomoving<Units::Velocity>(this->c_rad , scalar_data.aexp);
    ConsState flux = riemann_M1(qL, qR, ctilde);
    flux = swapComponents(flux, dir);
    return flux;
  }

private:

  KOKKOS_INLINE_FUNCTION
  PrimState swapComponents(const PrimState &q, ComponentIndex3D comp) const
  {
    switch( comp )
    {
      case IX:
        return q;
      case IY:
        return PrimState{q.e_rad, q.N_rad, q.fy_rad, q.fx_rad, q.fz_rad};
      case IZ:
        return PrimState{q.e_rad, q.N_rad, q.fz_rad, q.fy_rad, q.fx_rad};
      default:
        DYABLO_ASSERT_KOKKOS_DEBUG(false, "invalid component");
        return PrimState{};
    }
  }

  /* Already implemented : PrimState == ConsState
  KOKKOS_INLINE_FUNCTION
  ConsState swapComponents(const ConsState &u, ComponentIndex3D comp) const;
  {
    ...
  }
  */

  KOKKOS_INLINE_FUNCTION
  ConsState riemann_M1( PrimState qleft, PrimState qright, real_t ctilde ) const
  {
    // RHD part

    // Maximum wave speed
    real_t cmax = ctilde;

    // Conservative variables
    ConsState uleft, uright;

    uleft.N_rad   = qleft.N_rad;   uright.N_rad  = qright.N_rad;
    uleft.e_rad   = qleft.e_rad;   uright.e_rad  = qright.e_rad;
    uleft.fx_rad  = qleft.fx_rad;  uright.fx_rad = qright.fx_rad;
    uleft.fy_rad  = qleft.fy_rad;  uright.fy_rad = qright.fy_rad;
    uleft.fz_rad  = qleft.fz_rad;  uright.fz_rad = qright.fz_rad;

    //===============================
    // Compute left and right fluxes
    //===============================
    ConsState fleft, fright;


    // Note: in practice, optical depth decreases with hardness
    // so that hard photons diffuse more in the optically thick regime.
    // This _could_ be compensated by writing
    //   F_E = <h nu w_nu> / <w_nu> F_N,
    // with w_nu   = 1/(1+3 tau_nu)
    //      tau_nu = n_a sigma_nu N / |grad(N)|.
    //      n_a       is the number density of absorber
    //      sigma_nu  is the cross section at the wavelength with that
    //                absorber
    // Optically thin: tau_nu << 1, w_nu = 1
    // Optically thick: tau_nu >> 1, w_nu → 1/3  (in 3D)
    // One could take as well 1 / sqrt(1 + 9 tau_nu^2).
    // See Levermore & Pomraning 1981 for discussion on possible choices
    // Mean photon energy
    real_t epsl = uleft.N_rad  > 0 ? uleft.e_rad  / uleft.N_rad  : 0.;
    real_t epsr = uright.N_rad > 0 ? uright.e_rad / uright.N_rad : 0.;

    // Photon number density: F^0
    fleft.N_rad  = uleft.fx_rad;
    fright.N_rad = uright.fx_rad;

    // Photon energy density: F^1 = (E/N) F^0
    fleft.e_rad  = epsl * uleft.fx_rad;
    fright.e_rad = epsr * uright.fx_rad;

    auto Eddington = [&](real_t fx, real_t fy, real_t fz, real_t nn, real_t c, int i, int j) {
          real_t c2n = nn * c * c; // 2 flop
          real_t ff = 0.;
          real_t arg, chi, res = 0.;
          real_t n[3];
          n[0] = 0.;
          n[1] = 0.;
          n[2] = 0.;
          if(nn > 0)
          {
            ff = SQRT(fx * fx + fy * fy + fz * fz); // 6 flop

            if(ff > 0)
              {
                n[0] = fx / ff;
                n[1] = fy / ff;
                n[2] = fz / ff;
              }
              ff = FMIN(ff / (c * nn), 1.0); // 2flop
          }
          arg = FMAX(4. - 3.*ff * ff, 0.); // 4 flop
          chi = FMAX((3. + 4.*ff * ff) / (5. + 2.*SQRT(arg)),1./3.); // 7 flops
          if(i == j) res = (1. - chi) / 2.*c2n; // 1 flops on average
          arg = (3.*chi - 1.) / 2.*c2n;
          res += arg * n[i] * n[j];
          return res;
        };

    // Number flux, x
    fleft.fx_rad = Eddington(uleft.fx_rad,uleft.fy_rad,uleft.fz_rad,uleft.N_rad,cmax,0,0);
    fright.fx_rad= Eddington(uright.fx_rad,uright.fy_rad,uright.fz_rad,uright.N_rad,cmax,0,0);

    // Number flux, y
    fleft.fy_rad = Eddington(uleft.fx_rad,uleft.fy_rad,uleft.fz_rad,uleft.N_rad,cmax,1,0);
    fright.fy_rad= Eddington(uright.fx_rad,uright.fy_rad,uright.fz_rad,uright.N_rad,cmax,1,0);

    // Number flux, z
    fleft.fz_rad = Eddington(uleft.fx_rad,uleft.fy_rad,uleft.fz_rad,uleft.N_rad,cmax,2,0);
    fright.fz_rad= Eddington(uright.fx_rad,uright.fy_rad,uright.fz_rad,uright.N_rad,cmax,2,0);

    //==============================
    // Compute Lax-Friedrich fluxes
    //==============================
    return HALF_F * ( fleft + fright - cmax*(uright - uleft) );
  }

};

class HyperbolicPolicy_BoundaryConditions_RadSlope_Default
{
private:
  using HyperbolicPolicy_State = HyperbolicPolicy_State_RadSlope;
  using CellIndex     = ForeachCell::CellIndex;
  using CellMetaData  = ForeachCell::CellMetaData;
  using offset_t      = CellIndex::offset_t;

  Kokkos::Array<BoundaryConditionType, 3> bc_min, bc_max;

public:
  using PrimState = typename HyperbolicPolicy_State::PrimState;
  using ConsState = typename HyperbolicPolicy_State::ConsState;

  struct Params{
    Kokkos::Array<BoundaryConditionType, 3> bc_min, bc_max;
  };

  static Params getParams( ConfigMap& configMap )
  {
    return {
      .bc_min = {
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_xmin", BC_ABSORBING),
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_ymin", BC_ABSORBING),
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_zmin", BC_ABSORBING)
      },
      .bc_max = {
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_xmax", BC_ABSORBING),
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_ymax", BC_ABSORBING),
        configMap.getValue<BoundaryConditionType>("mesh","boundary_type_zmax", BC_ABSORBING)
      }
    };
  }

  HyperbolicPolicy_BoundaryConditions_RadSlope_Default( const Params& params, const ScalarSimulationData& )
  : bc_min(params.bc_min),
    bc_max(params.bc_max)
  {}

  template < typename Array_t, typename Policy_t>
  KOKKOS_INLINE_FUNCTION
  ConsState getBoundaryValue( const Policy_t      &policy,
                              const Array_t       &U,
                              const CellIndex     &iCell_boundary,
                              const CellMetaData  &metadata) const
  {
    CellIndex iCell_inside;
    offset_t  offset;
    iCell_boundary.getBoundaryPosAndOffset(iCell_inside, offset);

    auto sign = [](int x){return (x>0)-(x<0);};

    CellIndex::offset_t symmetric_offset {
      (-offset[IX] + sign(offset[IX])),
      (-offset[IY] + sign(offset[IY])),
      (-offset[IZ] + sign(offset[IZ]))
    };

    CellIndex iCell_sym = iCell_inside + symmetric_offset;
    ConsState u_sym = policy.getConsState( U, iCell_sym );
    ConsState res = u_sym;

    if ( (offset[IX] > 0 && bc_max[IX] == BC_REFLECTING)
      || (offset[IX] < 0 && bc_min[IX] == BC_REFLECTING) )
    {
        res.fx_rad = -u_sym.fx_rad;
    }
    if ( (offset[IY] > 0 && bc_max[IY] == BC_REFLECTING)
      || (offset[IY] < 0 && bc_min[IY] == BC_REFLECTING) )
    {
        res.fy_rad = -u_sym.fy_rad;
    }
    if ( (offset[IZ] > 0 && bc_max[IZ] == BC_REFLECTING)
      || (offset[IZ] < 0 && bc_min[IZ] == BC_REFLECTING) )
    {
        res.fz_rad = -u_sym.fz_rad;
    }

    return res;
  }

  template < typename Array_t, typename Policy_t>
  KOKKOS_INLINE_FUNCTION
  ConsState getBoundaryFlux(  const Policy_t      &policy,
                              const Array_t       &U,
                              const CellIndex     &iCell_boundary,
                              const PrimState     &q_in_reconstructed,
                              const CellMetaData  &metadata) const
  {
    CellIndex iCell_ref;
    offset_t  offset;
    iCell_boundary.getBoundaryPosAndOffset(iCell_ref, offset);

    bool dir_IX = offset[IX] == -1 || offset[IX] == 1;
    bool dir_IY = offset[IY] == -1 || offset[IY] == 1;
    bool dir_IZ = offset[IZ] == -1 || offset[IZ] == 1;
    DYABLO_ASSERT_KOKKOS_DEBUG( (int)dir_IX + (int)dir_IY + (int)dir_IZ == 1
                              , "offset is not compatible with getBoundaryFlux" );

    ComponentIndex3D dir = IZ;
    if( dir_IX )
      dir = IX;
    else if( dir_IY )
      dir = IY;
    else if( dir_IZ )
      dir = IZ;
    else
      DYABLO_ASSERT_KOKKOS_DEBUG(false, "Internal error! Should not happen");

    const PrimState& q_in = q_in_reconstructed;

    PrimState q_out = q_in;
    {
      if ( (offset[IX] > 0 && bc_max[IX] == BC_REFLECTING)
        || (offset[IX] < 0 && bc_min[IX] == BC_REFLECTING) )
      {
          q_out.fx_rad = -q_in.fx_rad;
    }
      if ( (offset[IY] > 0 && bc_max[IY] == BC_REFLECTING)
        || (offset[IY] < 0 && bc_min[IY] == BC_REFLECTING) )
    {
          q_out.fy_rad = -q_in.fy_rad;
    }
      if ( (offset[IZ] > 0 && bc_max[IZ] == BC_REFLECTING)
        || (offset[IZ] < 0 && bc_min[IZ] == BC_REFLECTING) )
      {
          q_out.fz_rad = -q_in.fz_rad;
      }
    }

    const PrimState& qL = (offset[dir] == 1) ? q_in : q_out;
    const PrimState& qR = (offset[dir] == 1) ? q_out : q_in;

    ConsState flux_out = policy.riemann_solver(qL, qR, dir);

    return flux_out;
  }
};

class HyperbolicPolicy_RadSlope_impl
  : public HyperbolicPolicy_State_RadSlope,
    public HyperbolicPolicy_RiemannSolver_RadSlope_M1,
    public HyperbolicPolicy_Slope_zero<HyperbolicPolicy_State_RadSlope>,
    public HyperbolicPolicy_BoundaryConditions_RadSlope_Default  // RT doesn't work with reconstruction
{
private:
  using CellIndex     = ForeachCell::CellIndex;
  using CellMetaData  = ForeachCell::CellMetaData;
  using State = HyperbolicPolicy_State_RadSlope;

  using RiemannSolver_t = HyperbolicPolicy_RiemannSolver_RadSlope_M1;
  using Slope_t = HyperbolicPolicy_Slope_zero<HyperbolicPolicy_State_RadSlope>;
  using BoundaryConditions_t = HyperbolicPolicy_BoundaryConditions_RadSlope_Default;

public:
  using PrimState = State::PrimState;
  using ConsState = State::ConsState;

  struct Params{
    HyperbolicPolicy_RadSlope_Params policy_params;
    BoundaryConditions_t::Params bc_params;
    Slope_t::Params slope_params;
  };

  static Params getParams( ConfigMap& configMap )
  {
    return {
      .policy_params = HyperbolicPolicy_RadSlope_Params::from_configmap(configMap),
      .bc_params = BoundaryConditions_t::getParams(configMap),
      .slope_params = Slope_t::getParams(configMap)
    };
  }

  HyperbolicPolicy_RadSlope_impl( const Params& params, const ScalarSimulationData& scalar_data )
  : HyperbolicPolicy_State_RadSlope(params.policy_params),
    HyperbolicPolicy_RiemannSolver_RadSlope_M1(params.policy_params, scalar_data),
    Slope_t(params.slope_params),
    BoundaryConditions_t(params.bc_params, scalar_data)
  {}
public:
  KOKKOS_INLINE_FUNCTION
  constexpr static bool has_postProcess()
  {return false;}

  void printWarnings() const
  {}
};

using HyperbolicPolicy_RadSlope = HyperbolicPolicy_base< HyperbolicPolicy_RadSlope_impl >;

} //namespace dyablo