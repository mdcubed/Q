!------------------------------------------------------------------------------!
! Pure 6-DOF Boresch orientational restraint kernel for Q6.                    !
!------------------------------------------------------------------------------!
module boresch
  implicit none
  private

  real(8), parameter :: PI_D = 3.14159265358979323846_8
  real(8), parameter :: COLLINEAR_TOL = 1.0e-12_8

  type, public :: boresch_restraint_type
    integer :: iA = 0, iB = 0, iC = 0, ja = 0, jb = 0, jc = 0
    real(8) :: r0 = 0.0_8
    real(8) :: thA0 = 0.0_8, thB0 = 0.0_8
    real(8) :: phA0 = 0.0_8, phB0 = 0.0_8, phC0 = 0.0_8
    real(8) :: kr = 0.0_8, kthA = 0.0_8, kthB = 0.0_8
    real(8) :: kphA = 0.0_8, kphB = 0.0_8, kphC = 0.0_8
    integer :: ipsi = 0
    real(8) :: lambda_restr = 1.0_8
  end type boresch_restraint_type

  public :: eval_boresch

contains

  pure function cross_prod(u, v) result(w)
    real(8), intent(in) :: u(3), v(3)
    real(8) :: w(3)
    w(1) = u(2)*v(3) - u(3)*v(2)
    w(2) = u(3)*v(1) - u(1)*v(3)
    w(3) = u(1)*v(2) - u(2)*v(1)
  end function cross_prod

  pure subroutine eval_angle(xi, xj, xk, theta, gi, gj, gk)
    ! Angle i-j-k in [0, pi] with vertex j and exact analytical gradients.
    real(8), intent(in)  :: xi(3), xj(3), xk(3)
    real(8), intent(out) :: theta, gi(3), gj(3), gk(3)
    real(8) :: rji(3), rjk(3), c(3), d1, d2, d1_sq, d2_sq, c_norm, dot_uv

    rji = xi - xj
    rjk = xk - xj
    d1_sq = dot_product(rji, rji)
    d2_sq = dot_product(rjk, rjk)
    d1 = sqrt(d1_sq)
    d2 = sqrt(d2_sq)
    if (d1 < COLLINEAR_TOL .or. d2 < COLLINEAR_TOL) then
      theta = 0.0_8
      gi = 0.0_8
      gj = 0.0_8
      gk = 0.0_8
      return
    end if

    c = cross_prod(rji, rjk)
    c_norm = sqrt(dot_product(c, c))
    dot_uv = dot_product(rji, rjk)
    theta = atan2(c_norm, dot_uv)

    ! Guard collinearity (sin(theta) < 1e-12).
    if (c_norm < COLLINEAR_TOL * d1 * d2) then
      gi = 0.0_8
      gj = 0.0_8
      gk = 0.0_8
      return
    end if

    gi = cross_prod(rji, c) / (d1_sq * c_norm)
    gk = cross_prod(c, rjk) / (d2_sq * c_norm)
    gj = -(gi + gk)
  end subroutine eval_angle

  pure subroutine eval_dihedral(xi, xj, xk, xl, phi, gi, gj, gk, gl)
    ! IUPAC right-handed dihedral i-j-k-l in (-pi, pi] with Blondel-Karplus
    ! (1996) singularity-free analytical gradients.
    real(8), intent(in)  :: xi(3), xj(3), xk(3), xl(3)
    real(8), intent(out) :: phi, gi(3), gj(3), gk(3), gl(3)
    real(8) :: F(3), G(3), H(3), A(3), B(3), Ghat(3), BxA(3), grad_G(3)
    real(8) :: normF, normG, normH, normA2, normB2, normA, normB
    real(8) :: y_sin, x_cos, fg_coeff, hg_coeff

    F = xi - xj
    G = xj - xk
    H = xl - xk

    normF = sqrt(dot_product(F, F))
    normG = sqrt(dot_product(G, G))
    normH = sqrt(dot_product(H, H))
    if (normF < COLLINEAR_TOL .or. normG < COLLINEAR_TOL .or. normH < COLLINEAR_TOL) then
      phi = 0.0_8
      gi = 0.0_8
      gj = 0.0_8
      gk = 0.0_8
      gl = 0.0_8
      return
    end if

    A = cross_prod(F, G)
    B = cross_prod(H, G)
    normA2 = dot_product(A, A)
    normB2 = dot_product(B, B)
    normA = sqrt(normA2)
    normB = sqrt(normB2)

    ! Guard collinearity (sin(theta) < 1e-12 for either adjacent bond angle).
    if (normA < COLLINEAR_TOL * normF * normG .or. &
        normB < COLLINEAR_TOL * normH * normG) then
      phi = 0.0_8
      gi = 0.0_8
      gj = 0.0_8
      gk = 0.0_8
      gl = 0.0_8
      return
    end if

    Ghat = G / normG
    BxA = cross_prod(B, A)
    y_sin = dot_product(BxA, Ghat)
    x_cos = dot_product(A, B)
    phi = atan2(y_sin, x_cos)
    if (phi <= -PI_D) phi = phi + 2.0_8 * PI_D

    fg_coeff = dot_product(F, G) / (normG * normA2)
    hg_coeff = dot_product(H, G) / (normG * normB2)

    gi = -(normG / normA2) * A
    gl =  (normG / normB2) * B
    grad_G = fg_coeff * A - hg_coeff * B
    gj = -gi + grad_G
    gk = -grad_G - gl
  end subroutine eval_dihedral

  pure subroutine eval_boresch(xA, xB, xC, x_a, x_b, x_c, &
                               r0, thA0, thB0, phA0, phB0, phC0, &
                               kr, kthA, kthB, kphA, kphB, kphC, &
                               lambda_eff, energy, fA, fB, fC, f_a, f_b, f_c, vals)
    ! Evaluate 6-DOF Boresch restraint potential energy, analytical forces
    ! (f = -dU/dx), and internal coordinates vals = (/r, thA, thB, phA, phB, phC/).
    real(8), intent(in)  :: xA(3), xB(3), xC(3), x_a(3), x_b(3), x_c(3)
    real(8), intent(in)  :: r0, thA0, thB0, phA0, phB0, phC0
    real(8), intent(in)  :: kr, kthA, kthB, kphA, kphB, kphC, lambda_eff
    real(8), intent(out) :: energy, fA(3), fB(3), fC(3), f_a(3), f_b(3), f_c(3), vals(6)

    real(8) :: dr_vec(3), r, dthA, dthB, dphA, dphB, dphC
    real(8) :: thA, thB, phA, phB, phC
    real(8) :: gr_A(3), gr_al(3)
    real(8) :: gthA_B(3), gthA_A(3), gthA_al(3)
    real(8) :: gthB_A(3), gthB_al(3), gthB_bl(3)
    real(8) :: gphA_C(3), gphA_B(3), gphA_A(3), gphA_al(3)
    real(8) :: gphB_B(3), gphB_A(3), gphB_al(3), gphB_bl(3)
    real(8) :: gphC_A(3), gphC_al(3), gphC_bl(3), gphC_cl(3)
    real(8) :: dU_dr, dU_dthA, dU_dthB, dU_dphA, dU_dphB, dU_dphC
    real(8) :: dr_diff

    dr_vec = xA - x_a
    r = sqrt(dot_product(dr_vec, dr_vec))
    if (r > COLLINEAR_TOL) then
      gr_A = dr_vec / r
      gr_al = -gr_A
    else
      gr_A = 0.0_8
      gr_al = 0.0_8
    end if

    call eval_angle(xB, xA, x_a, thA, gthA_B, gthA_A, gthA_al)
    call eval_angle(xA, x_a, x_b, thB, gthB_A, gthB_al, gthB_bl)
    call eval_dihedral(xC, xB, xA, x_a, phA, gphA_C, gphA_B, gphA_A, gphA_al)
    call eval_dihedral(xB, xA, x_a, x_b, phB, gphB_B, gphB_A, gphB_al, gphB_bl)
    call eval_dihedral(xA, x_a, x_b, x_c, phC, gphC_A, gphC_al, gphC_bl, gphC_cl)

    dr_diff = r - r0
    dthA = thA - thA0
    dthB = thB - thB0
    dphA = atan2(sin(phA - phA0), cos(phA - phA0))
    dphB = atan2(sin(phB - phB0), cos(phB - phB0))
    dphC = atan2(sin(phC - phC0), cos(phC - phC0))

    energy = 0.5_8 * lambda_eff * ( &
               kr   * dr_diff * dr_diff + &
               kthA * dthA    * dthA    + &
               kthB * dthB    * dthB    + &
               kphA * dphA    * dphA    + &
               kphB * dphB    * dphB    + &
               kphC * dphC    * dphC )

    dU_dr   = lambda_eff * kr   * dr_diff
    dU_dthA = lambda_eff * kthA * dthA
    dU_dthB = lambda_eff * kthB * dthB
    dU_dphA = lambda_eff * kphA * dphA
    dU_dphB = lambda_eff * kphB * dphB
    dU_dphC = lambda_eff * kphC * dphC

    fA  = -(dU_dr*gr_A  + dU_dthA*gthA_A  + dU_dthB*gthB_A  + &
            dU_dphA*gphA_A  + dU_dphB*gphB_A  + dU_dphC*gphC_A)
    fB  = -(dU_dthA*gthA_B  + dU_dphA*gphA_B  + dU_dphB*gphB_B)
    fC  = -(dU_dphA*gphA_C)
    f_a = -(dU_dr*gr_al + dU_dthA*gthA_al + dU_dthB*gthB_al + &
            dU_dphA*gphA_al + dU_dphB*gphB_al + dU_dphC*gphC_al)
    f_b = -(dU_dthB*gthB_bl + dU_dphB*gphB_bl + dU_dphC*gphC_bl)
    f_c = -(dU_dphC*gphC_cl)

    vals = (/ r, thA, thB, phA, phB, phC /)
  end subroutine eval_boresch

end module boresch
