import os 
import yaml
from types import SimpleNamespace

class ConfigLoader:
    def __init__(self,config_path="config.yaml"):
        self.config=SimpleNamespace()
        if not os.path.exists(config_path):
            config_path=os.path.join(os.path.dirname(__file__),"config.yaml")
        if os.path.exists(config_path):
            self.config_path = config_path 
        else:
            raise FileNotFoundError(f"the {config_path} Config file not found")
        self.config=self.load_config()

    def load_config(self):
        def dic_2_obj(data):
            if isinstance(data,dict):
                return SimpleNamespace(**{k:dic_2_obj(v) for k,v in data.items()})
            else:
                return data
        with open(self.config_path,'r',encoding='utf-8') as f:
            config_dic=yaml.safe_load(f)
        config_obj=dic_2_obj(config_dic)
        return config_obj

    def __getattr__(self,name):
        keys=name.split(".")
        print(keys,len(keys))
        v = object.__getattribute__(self, 'config')
        for key in keys:
            if key in vars(v):
                v=getattr(v,key)
            else:
                raise AttributeError(f"the {name} is not a valid attribute")
        return v
