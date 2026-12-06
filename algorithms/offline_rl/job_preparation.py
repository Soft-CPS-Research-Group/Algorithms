"""Offline optimization as an optional phase of the shared job lifecycle.

The runner owns directories, simulation, evaluation, KPIs and manifests. This
mixin only trains the agent's policy from its explicit transition dataset.
"""
from copy import deepcopy
from pathlib import Path


class OfflineTrainingPreparation:
    requires_final_pipeline_stage = True

    def _defer_offline_training(self, config):
        hyper = (config or {}).get('algorithm', {}).get('hyperparameters', {})
        if hyper.get('offline_training') is None:
            return False
        if hyper.get('model_dir'):
            raise ValueError('Choose model_dir or offline_training, not both')
        self._offline_job_config = deepcopy(config)
        return True

    def prepare_training(self, output_dir, context=None):
        config = getattr(self, '_offline_job_config', None)
        if config is None:
            return
        from algorithms.offline_rl.bc_trainer import BCTrainingConfig, train_single_seed as train_bc
        from algorithms.offline_rl.iql_trainer import IQLTrainingConfig, train_single_seed as train_iql
        from algorithms.offline_rl.iql_entity_trainer import (
            train_entity_multi_seed, train_entity_single_seed,
        )
        from algorithms.offline_rl.cql_entity_trainer import (
            CQLTrainingConfig, train_cql_multi_seed, train_cql_single_seed,
        )

        hyper = config['algorithm']['hyperparameters']
        preparation = hyper['offline_training']
        source = Path(preparation['dataset_path']).expanduser().resolve()
        output = Path(output_dir).resolve()
        seed = int(config.get('training', {}).get('seed', 22))
        params = dict(preparation.get('parameters') or {})
        params.setdefault('device', hyper.get('device', 'cpu'))
        name = type(self).__name__
        if name in {'BCAgent', 'IQLAgent'}:
            trainer, settings = (train_bc, BCTrainingConfig) if name == 'BCAgent' else (train_iql, IQLTrainingConfig)
            if not source.is_file():
                raise ValueError('BC/IQL offline_training.dataset_path must be a transition parquet file')
            trainer(source, output, seed=seed, config=settings(**params))
        else:
            if not source.is_dir():
                raise ValueError('Entity offline_training.dataset_path must be a directory of transition parquets')
            from algorithms.offline_rl.entity_dataset import validate_collection_contract
            validate_collection_contract(source, preparation.get('collection_contract'), config.get('simulator', {}).get('dataset_path'))
            groups = preparation.get('groups')
            if preparation.get('policy_scope') == 'member':
                from algorithms.offline_rl.entity_dataset import member_training_groups, select_entity_seed_files
                files = select_entity_seed_files(source, preparation.get('train_data_seeds'), preparation.get('val_seeds'))
                groups = member_training_groups(files)
            if not groups:
                topology = config.get('topology', {})
                groups = [{'obs_dim': obs, 'action_dim': act} for obs, act in sorted(set(zip(
                    topology.get('observation_dimensions', []), topology.get('action_dimensions', [])
                ))) if act > 0]
            if not groups:
                raise ValueError('Entity offline training needs groups or an attached job topology')
            if name == 'BCEntityAgent':
                from algorithms.offline_rl.bc_entity_agent import train_behavior_group
                settings = BCTrainingConfig(**params)
            elif name == 'CQLEntityAgent':
                single, multi = train_cql_single_seed, train_cql_multi_seed
                settings = CQLTrainingConfig(**params)
            else:
                single, multi = train_entity_single_seed, train_entity_multi_seed
                settings = IQLTrainingConfig(**params)
            from algorithms.offline_rl.entity_schema import policy_directory
            time_limits = dict(preparation.get('time_limit_transitions_by_seed') or {})
            contract = preparation.get('collection_contract')
            if contract:
                for data_seed in (preparation.get('train_data_seeds') or []) + (preparation.get('val_seeds') or []):
                    time_limits.setdefault(data_seed, contract['episode_time_steps'] - 1)
            for group in groups:
                obs, act = int(group['obs_dim']), int(group['action_dim'])
                member = group.get('building_id')
                group_dir = output / policy_directory(obs, act, member)
                options = {
                    'obs_dim': obs,
                    'action_dim': act,
                    'config': settings,
                    'train_data_seeds': preparation.get('train_data_seeds'),
                    'val_seeds': preparation.get('val_seeds'),
                }
                if time_limits:
                    options['time_limits'] = time_limits
                if member is not None:
                    options['building_id'] = member
                if name == 'BCEntityAgent':
                    train_behavior_group(source, group_dir, seeds=preparation.get('optimizer_seeds') or [seed], **options)
                elif preparation.get('optimizer_seeds'):
                    multi(source, group_dir, seeds=preparation['optimizer_seeds'], **options)
                else:
                    single(source, group_dir, seed=seed, **options)
        # Construct the same public agent class with the newly trained policy.
        prepared_config = deepcopy(config)
        prepared_config['algorithm']['hyperparameters'] = {
            'model_dir': str(output), 'device': hyper.get('device', 'cpu')
        }
        for key in ('fallback_policy', 'rule_members', 'storage_soc_envelope'):
            if hyper.get(key) is not None:
                prepared_config['algorithm']['hyperparameters'][key] = hyper[key]
        self._offline_job_config = None
        was_frozen = self.frozen
        self.__init__(config=prepared_config)
        self.frozen = was_frozen
        self.prepared_model_dir = str(output)
