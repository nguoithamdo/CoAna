# What the columns mean

{{include: columns_reference}}

Any column not listed above can be looked up from Python:

```python
from oligomer_analysis import column_docs

print(column_docs.describe("mean_smallworld_S"))
print(column_docs.undocumented(df.columns))   # anything this version does not describe
```
