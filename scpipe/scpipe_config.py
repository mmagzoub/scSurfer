#!/usr/bin/env python
import json
from collections import OrderedDict
import valideer
import sys
import os
import os.path as osp

pkg_path = osp.split(osp.abspath(__file__))[0]
scutil_path = osp.join(pkg_path, 'scutil')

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
                "path_to_alignments": "string",
                "+path_to_h5ad": "string",
                "+path_to_outputs": "string",
                # "+path_to_scpipe": "string",
                # "+path_to_scutil": "string",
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
                json.load(
                    f,
                    object_pairs_hook=OrderedDict,
                ),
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

        # add the module to sys.path and import it's parser
        sys.path += [
            osp.join(
                # self.globals['path_to_scutil'],
                # 'scutil',
                scutil_path,
                self.module_spec[module]['path'],
            )
                ]
        # __import__ is part of `importlib` and underlies the python import
        # statement. you can pass `str` names to __import__ but not to `import $foo`.
        imported_module = __import__(
            osp.splitext(
                osp.basename(self.module_spec[module]['path'])
            )[0]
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
