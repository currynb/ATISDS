"""Describe initial soft projection independently of recovery constraints."""


def projection_application(enabled, accepted, selected_rank, recovery_rank, alpha):
    values = [float(value) for value in alpha]
    if len(values) != selected_rank or not 0 <= recovery_rank <= selected_rank:
        raise ValueError('Inconsistent projection rank/alpha')
    applied = bool(enabled and accepted and recovery_rank > 0 and any(value > 1e-12 for value in values))
    return {'enabled_by_config': bool(enabled), 'accepted_by_gate': bool(accepted),
            'applied': applied, 'selected_rank': int(selected_rank),
            'recovery_basis_rank': int(recovery_rank),
            'applied_rank': int(recovery_rank) if applied else 0,
            'applied_alpha': values if applied else [0.0] * selected_rank}
