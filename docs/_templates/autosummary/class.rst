{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
{%- if objname.endswith("Config") or objname == "Inference" %}
   :member-order: bysource
   :no-inherited-members:
{%- endif %}
