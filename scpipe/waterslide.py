'''Pipeline workflow executer.

Takes a configuration file specifying different modules as input and executes
them in series.
'''
import os
import os.path as osp
import json
import yaml
import configargparse
import subprocess
# package specific modules
# consider adopting proper package structure in the future so these
# are relative imports
pkg_path = osp.split(osp.abspath(__file__))[0]
scutil_path = osp.join(pkg_path, 'scutil')

import sys
# sys.path += ["/home/mo/shared_repos/scpipe", "/home/mo/shared_repos/scutil"]
# sys.path += ["/scratch3/mo/singlecell/scpipe", "/scratch3/mo/singlecell/scutil"]
sys.path = [pkg_path, scutil_path,] + sys.path

import scpipe_config
# import slurm # adapted from David Kelley

################################################
# execution class
################################################


class Waterslide(object):
    '''
    Executes the steps of an scPipe pipeline given a validated
    configuration.
    
    Attributes
    ----------
    config : scpipe_config.scpipeConfig
        validated configuration object.
    
    Methods
    -------
    launch_module_process(cmd: str)
        launch a module process given a shell command.
    run_module(module: str)
        execute the specified module using parameters
        from the validated configuration.
    run_pipeline()
        executes all steps in the pipeline in serial.
    '''


    def __init__(
        self, 
        config: scpipe_config.scpipeConfig,
        use_slurm: bool=False,
    ) -> None:
        '''
        Executes the steps of an scPipe pipeline given a validated
        configuration.
        
        Parameters
        ----------
        config : scpipe_config.scpipeConfig
            validated scpipe configuration object.
        use_slurm : bool
            execute jobs on slurm nodes.
        
        Returns
        -------
        None.
        '''
        self.config = config
        self.use_slurm = use_slurm
        return

    
    def launch_module_process(
        self,
        cmd: list,
        options: dict={},
    ) -> None:
        '''Launch a process executing the specified shell command.
        
        Parameters
        ----------
        cmd : list
            list of arguments specifying a shell command to execute.
        module : str
            name of the module being executed.
        options : dict
            out_path, module name and non-default options to pass to slurm.
            keys:
                out_path - str
                module - str
                gpu - int
                cpu - int
                slurm_mem - int
                slurm_time - str, DD-HH:MM:SS
        
        Returns
        -------
        None.
        '''
#         if self.use_slurm:
#             # use the standard queue unless otherwise specified
#             # if we specify a GPU, use the GPU queue even if the user forgot
#             # to request it
#             queue = options.get('queue', 'standard') if options.get('gpu', 0)==0 else 'gpu'
            
#             cmd = ' '.join(cmd)
#             job = slurm.Job(
#                 cmd,
#                 name='waterslide',
#                 out_file=osp.join(options.get('out_path', None), 
#                                   options.get('module', 'waterslide')+'.out'),
#                 err_file=osp.join(options.get('out_path', None), 
#                                   options.get('module', 'waterslide')+'.err'),
#                 queue=queue,
#                 gpu=options.get('gpu', 0),
#                 cpu=options.get('slurm_cpu', 1),
#                 mem=options.get('slurm_mem', 64000),
#                 time=options.get('slurm_time','24:00:00'),
#             )
#             slurm.multi_run([job], verbose=True)
#         else:

        stdout_file = osp.join(
            options.get('out_path', None), 
            options.get('module', 'waterslide')+'.out'
        )
        stderr_file = osp.join(
            options.get('out_path', None), 
            options.get('module', 'waterslide')+'.err'
        )
        stdout = open(stdout_file, 'w')
        stderr = open(stderr_file, 'w')
        proc = subprocess.run(cmd, stdout=stdout, stderr=stderr)
        stdout.close()
        stderr.close()

        if proc.returncode != 0:
            mod_name = options['module']
    
            stderr = open(stderr_file, "r")
            err_message = stderr.read()
            stderr.close()
            
            msg = f'{mod_name} did not complete execution...\n{err_message}'
            raise RuntimeError(msg)
            
        return
    
    
    def run_module(
        self, 
        module: str,
    ) -> None:
        '''Run the specified module.
        
        Parameters
        ----------
        module : str
            module name in `.config.pipeline`.
        
        Returns
        -------
        None.
        '''
        if module not in self.config.pipeline:
            msg = f'{module} is not defined in `.config.pipeline`.'
            raise ValueError(msg)
        
        # get the module config and save a copy to the output
        # directory for the project
        module_config = self.config.get_module_param_dict(
            module = module,
        )
        if type(module_config) != dict:
            msg = f'module configuration must be a dict, not {type(module_config)}'
            raise ValueError(msg)
        
        module_config_output_path = osp.join(
            self.config.globals['path_to_outputs'],
            f'{module}_config.yaml',
        )
        with open(module_config_output_path, 'w') as f:
            yaml.dump(module_config, f)
        
        # construct the shell command to execute the module
        module_exec_cmd = [
            self.config.module_spec[module]['exec'],
            osp.join(
                # '/home/mo/shared_repos',
                # self.config.globals['path_to_scutil'],
                # 'scutil',
                scutil_path,
                self.config.module_spec[module]['path'],
            ),
            '--config',
            module_config_output_path,
        ]
        
        # check if the module specifies any compute requirements
        # we store the compute requirements in the module spec
        options = {}
        for k in ['gpu', 'slurm_mem', 'slurm_cpu', 'slurm_time']:
            if k in self.config.module_spec[module].keys():
                options[k] = self.config.module_spec[module][k]
                v = options[k]
                print(f'Compute requirement added:\n\t{k} = {v}')
        
        # set the output path for stderr/stdout files
        if 'out_path' in module_config:
            options['out_path'] = module_config['out_path']
        elif 'path_to_h5ad' in module_config:
            options['out_path'] = osp.split(
                module_config['path_to_h5ad']
            )[0]
        else:
            msg = 'no output path for stdout and stderr.'
            raise RuntimeError(msg)

        options['module'] = module

        self.launch_module_process(
            cmd=module_exec_cmd,
            options=options,
        )
        return

    
    def run_pipeline(
        self,
    ) -> None:
        '''Run all defined modules in the pipeline
        
        Returns
        -------
        None.
        '''
        for module in self.config.pipeline:
            print('='*15)
            print('Running %s'%module)
            print('='*15)
            self.run_module(module)
        return

################################################
# main()
################################################


def make_parser():
    parser = configargparse.ArgParser(
        description='execute a single cell RNA-seq pipeline',
    )
    parser.add_argument('--module_spec', type=str, required=True,
                       help='path to a module specification JSON file.')
    parser.add_argument('--config', type=str, required=True,
                       help='path to a pipeline configuration file.')
    parser.add_argument('--use_slurm', action="store_true", help="use slurm scheduler")
    
    return parser


def main():
    
    parser = make_parser()
    
    args = parser.parse_args()
    
    # check that our configuration files exist.
    if not osp.exists(args.module_spec):
        msg = f'{args.module_spec} does not exist.'
        raise FileNotFoundError(msg)
    if not osp.exists(args.config):
        msg = f'{args.config} does not exist.'
        raise FileNotFoundError(msg)    
    
    # validate the configuration file.
    # checks configuration layout and ensures all modules used
    # in the pipeline are actually defined.
    scConfig = scpipe_config.scpipeConfig(
        config_path = args.config,
        module_spec = args.module_spec,
    )
    
    # instantiate the `Waterslide` object which executes module steps
    slide = Waterslide(
        config = scConfig,
        use_slurm = args.use_slurm,
    )
    
    # run the pipeline
    slide.run_pipeline()
    
    return

################################################
# __main__
################################################


if __name__ == '__main__':
    main()
