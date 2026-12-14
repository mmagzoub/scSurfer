import os
import os.path as osp
import json
import yaml
import valideer
import configargparse
import subprocess

class scpipeConfig(object):
    '''
    Summarizes steps of a scRNAseq pipeline and the modules
    that will be utilized

    Attributes
    ----------
    json : dict
        the full .json configuration file
    pipeline : array
        sequence of steps to be called
    globals : dict
        parameters which will be available for all steps
    modules : dict
        module-specific parameters

    Methods
    -------
    module_param_dict(step)
        Generates module-specific config
    '''    
    
    def __init__(
        self, 
        config_path: str,
        module_spec: str,
    ) -> None:
        '''
        Summarizes steps of a scRNAseq pipeline runs and the modules
        that will be utilized
        
        Parameters
        ----------
        config_path : str
            path to a JSON config.
        module_spec : str
            path to a JSON specification of module names and locations.
            keys are module names (str), valued by hash tables.
            within each modules hash table, keys are:
                path - name of the module in `scutil`. e.g. "umap_ad.py".
                exec - executable for the module. e.g. "python" or "R".
            optional keys:
                gpu - int number of gpus to use.
                slurm_cpu - int number of cpus to launch on a slurm job.
                slurm_mem - int megabytes of memory to use for a slurm job.
                slurm_time - str 'DD-HH:MM:SS' timeout for a slurm job.
        
        Returns
        -------
        None.
        '''
        # schema is defined using the `valideer` syntax
        # a leading `+` indicates that a field is required, 
        # whereas otherwise a field is assumed to be optional
        config_schema = {
            "+pipeline": ["string"],
            "+globals": {
                "+path_to_h5ad": "string",
                "+path_to_outputs": "string",
                "+path_to_scratch": "string",
                "path_to_fastq_sample_sheet": "string",                
            },
            "+modules": {
                "util": "string",
                "out_change": "string"
                }
        }

        config_validator = valideer.parse(config_schema)
        
        with open(config_path, 'r') as f:
            self.config = config_validator.validate(
                json.load(f, object_pairs_hook=OrderedDict)
            )
            
            self.pipeline = self.config['pipeline']
            self.globals = self.config['globals']
            self.modules = self.config['modules']
            
        # each key in module spec must have the following properties
        # to be valid
        module_spec_schema = {
            "+path" : "string",
            "+exec" : "string"
        }
        
        module_spec_validator = valideer.parse(module_spec_schema)
        
        with open(module_spec, 'r') as f:
            self.module_spec = json.load(
                f,
                object_pairs_hook=OrderedDict,
            )
            
            for k in self.module_spec:
                module_spec_validator.validate(
                    self.module_spec[k],
                )
        
        for module in self.pipeline:
            if module not in self.module_spec.keys():
                msg = f'{module} is not described in the module specification.\n'
                msg += f'specify a path and executable for {module} to use it.'
                raise ValueError(msg)

        return

    def get_module_param_dict(
        self, 
        module: str,
    ) -> dict:
        '''Generates module-specific config
        
        Parameters
        ----------
        module : str
          module (step) for which to generate a configuration dict.
        
        Returns
        -------
        module_dict : dict
          global and module-specific parameters
        '''
        step = valideer.parse("string").validate(module)
        
        if module not in set(self.module_spec.keys()):
            raise ValueError(f'invalid step: {module} not defined in the module spec')
        
        # __import__ is part of `importlib` and underlies the python import
        # statement. you can pass `str` names to __import__ but not to `import $foo`.
        imported_module = __import__(
            osp.basename(self.module_spec[module]['path'])[0]
        )
        parser = imported_module.make_parser()
        args = parser._actions[1:]
        
        # get all the valid arguments we can pass to this module
        valid_args = [x.option_strings for x in args]
        valid_args = sum(valid_args, []) # concatenate lists
        valid_args = [x.replace('-','') for x in valid_args]
        
        # get module specific arguments, if any are present
        # and generate a combined set of arguments to the module
        # taking into account the global parameters
        module_args = self.modules.get(module, {})
        
        combined_config = {**self.globals, **module_args}
        # rename some attributes to match the CLIs
        combined_config['data'] = combined_config['path_to_h5ad']
        combined_config['out_path'] = combined_config['path_to_outputs']
        if 'path_to_fastq_sample_sheet' in combined_config.keys():
            combined_config['sample_sheet'] = combined_config['path_to_fastq_sample_sheet']
        
        # remove attributes that are not valid for this module
        combined_config = {
            k:v for k, v in combined_config.items() if k in valid_args
        }
        
        return combined_config

        
################################################
# main()
################################################

def make_parser():
    parser = configargparse.ArgParser(
        description='execute a single cell RNA-seq pipeline',
    )
    # parser.add_argument(
    #     '--module_spec',
    #     type=str,
    #     required=True,
    #     help='path to a module specification JSON file.'
    # )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='path to a pipeline configuration file.'
    )
    parser.add_argument(
        '--module',
        type=str,
        required=True,
        help='name of module to execute. must match one of names in `module_spec.json`'
    return parser


def main():
    
    parser = make_parser()
    args = parser.parse_args()

    module_spec = osp.split(osp.abspath(__file__))[0]
    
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
    if args.module not in scConfig.config.pipeline:
        msg = f'{args.module} is not defined in `.config.pipeline`.'
        raise ValueError(msg)
    # get the module config and save a copy to the output
    # directory for the project
    module_config = scConfig.config.get_module_param_dict(
        module = args.module,
    )
    if type(module_config) != dict:
        msg = f'module configuration must be a dict, not {type(module_config)}'
        raise ValueError(msg)
    
    # construct the shell command to execute the module
    cmd = [
        self.config.module_spec[module]['exec'],
        self.config.module_spec[module]['path'],
    ]
    # add module arguments using module_config dict
    cmd += [f'--{k} {v}' for k,v in module_config.items()]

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

################################################
# __main__
################################################


if __name__ == '__main__':
    main()