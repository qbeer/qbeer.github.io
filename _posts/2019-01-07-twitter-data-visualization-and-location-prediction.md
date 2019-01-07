---
title: Twitter data - an interactive visualization and location prediction
layout: post
date: 2019-01-07 21:00
image: "/assets/images/dslogo.png"
headerImage: true
tag:
- datascience
- python
- sklearn
- twitter
- angular
- leafletJS
star: true
category: blog
author: alexolar
description: With Twitter data provided by my university I was able to predict the locations of users based on their followers with varying accuracy
---

Abstract
========

During the years the university has built a database 
	using Twitter's public API and collected more than 3 TB of
	data to analyze. I got access to this dataset and attempted
	to predict the location of users based on their followers'
	location.

The problem itself is not a machine learning problem but
	an analytical approach and making assumptions about the behavior
	of users. Therefore I put an emphasis on visualization since the
	most crucial thing one does before any algorithmic solution
	is to analyze the visualized dataset.

The dataset
===========

I was provided with an undirected, full graph with bidirectional
data of followers. Meaning that the dataset I was given included all the
users and their followers who they followed as well. 

Localization
============

Using the locations of the user's followers I wanted to select the largest
group of closest followers and get the mean of their locations. The problem and 
the solution is well described but the implementation is not that straightforward
since the locations are provided as geographical coordinates, so not only is clustering not
trivial on the surface of the globe but also it is somewhat complicated to get 
the mean location of the users.

Since the number of clusters could not be estimated beforehand and I wanted to
select the most densely populated neighbor cluster I used **DBSCAN** clustering
which is density based and can relatively well cluster this type of data.
It was also a huge advantage that the *sklearn* package included the *Haversine* metric.

 The *Haversince formula* determines the great-circle distance 
between two points on a sphere given their longitudes and latitudes:

![png](/assets/images/20190107/haversine.png)

Where the angle - longitude or latitude - of a point. The central angle is defined as the fraction of the distance of the points over the radius **R**
of the sphere which is *6371 km* this case. The Haversine formula is described then as:

![png](/assets/images/20190107/haversine2.png)

The distance can be derived from this formula. *DBSCAN* takes a few more
arguments such as minimal distance to cluster on which was set to *5./6371.*
( ~ 5 km ) and the minimum samples in a cluster was set to 5. The longitudes and latitudes
were converted to radians and the clustering was done.

```python
%pylab inline
import pandas as pd
```

    Populating the interactive namespace from numpy and matplotlib



```python
data = pd.read_csv('both.csv')
data = pd.DataFrame(data.values[:, 1:5], columns=['lon', 'lat', 'plon', 'plat'])
data.head(n=10)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>lon</th>
      <th>lat</th>
      <th>plon</th>
      <th>plat</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>-73.974228</td>
      <td>40.740402</td>
      <td>-73.956551</td>
      <td>40.733932</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-0.109380</td>
      <td>51.514629</td>
      <td>-1.617727</td>
      <td>53.785324</td>
    </tr>
    <tr>
      <th>2</th>
      <td>11.965316</td>
      <td>57.701391</td>
      <td>11.970102</td>
      <td>57.703602</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-3.177368</td>
      <td>51.484031</td>
      <td>-3.419140</td>
      <td>51.706676</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-122.332845</td>
      <td>47.624431</td>
      <td>-122.678070</td>
      <td>48.506680</td>
    </tr>
    <tr>
      <th>5</th>
      <td>29.014727</td>
      <td>41.040287</td>
      <td>29.053541</td>
      <td>40.979324</td>
    </tr>
    <tr>
      <th>6</th>
      <td>-3.698262</td>
      <td>40.432953</td>
      <td>-0.349279</td>
      <td>39.458981</td>
    </tr>
    <tr>
      <th>7</th>
      <td>-122.415811</td>
      <td>37.778129</td>
      <td>-122.405975</td>
      <td>37.783192</td>
    </tr>
    <tr>
      <th>8</th>
      <td>-73.984697</td>
      <td>40.734274</td>
      <td>-73.954956</td>
      <td>40.784729</td>
    </tr>
    <tr>
      <th>9</th>
      <td>-83.747251</td>
      <td>42.305744</td>
      <td>-83.760040</td>
      <td>42.410336</td>
    </tr>
  </tbody>
</table>
</div>




```python
from astropy.coordinates import spherical_to_cartesian

def transform2cart(lon, lat):
    x, y, z = spherical_to_cartesian(6371, np.radians(lat), np.radians(lon))
    return np.array([x, y, z])
```


```python
dists = []

for row in data.values:
    lon, lat, plon, plat = row
    dist = np.linalg.norm(transform2cart(lon, lat) - transform2cart(plon, plat))
    dists.append(dist)
```

The algorithm generates outliers as well and sometimes there are no clusters at all. In all
those cases I just converted the geographical coordinates to cartesian coordinates, averaged them
and converted back to geolocations. For proper conversion I used the **astropy** package
which provided an implementation of conversion.

On the other hand, when the clustering was done properly I selected the largest cluster of
the followers of a user and averaged their locations as the above described manner.

```python
data = data.join(pd.DataFrame({'dist' : dists}))
data.head(n=10)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>lon</th>
      <th>lat</th>
      <th>plon</th>
      <th>plat</th>
      <th>dist</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>-73.974228</td>
      <td>40.740402</td>
      <td>-73.956551</td>
      <td>40.733932</td>
      <td>1.654017</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-0.109380</td>
      <td>51.514629</td>
      <td>-1.617727</td>
      <td>53.785324</td>
      <td>272.185273</td>
    </tr>
    <tr>
      <th>2</th>
      <td>11.965316</td>
      <td>57.701391</td>
      <td>11.970102</td>
      <td>57.703602</td>
      <td>0.375902</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-3.177368</td>
      <td>51.484031</td>
      <td>-3.419140</td>
      <td>51.706676</td>
      <td>29.863287</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-122.332845</td>
      <td>47.624431</td>
      <td>-122.678070</td>
      <td>48.506680</td>
      <td>101.398925</td>
    </tr>
    <tr>
      <th>5</th>
      <td>29.014727</td>
      <td>41.040287</td>
      <td>29.053541</td>
      <td>40.979324</td>
      <td>7.520451</td>
    </tr>
    <tr>
      <th>6</th>
      <td>-3.698262</td>
      <td>40.432953</td>
      <td>-0.349279</td>
      <td>39.458981</td>
      <td>305.289563</td>
    </tr>
    <tr>
      <th>7</th>
      <td>-122.415811</td>
      <td>37.778129</td>
      <td>-122.405975</td>
      <td>37.783192</td>
      <td>1.031550</td>
    </tr>
    <tr>
      <th>8</th>
      <td>-73.984697</td>
      <td>40.734274</td>
      <td>-73.954956</td>
      <td>40.784729</td>
      <td>6.144119</td>
    </tr>
    <tr>
      <th>9</th>
      <td>-83.747251</td>
      <td>42.305744</td>
      <td>-83.760040</td>
      <td>42.410336</td>
      <td>11.677400</td>
    </tr>
  </tbody>
</table>
</div>




```python
data.values.shape
```




    (7927, 5)




```python
accuracy = []
max_dist = 100 # km

for distance in np.linspace(1, max_dist, max_dist // 2):
    filtered_data = data.loc[data['dist'] < distance]
    accuracy.append(filtered_data.shape[0]/data.shape[0] * 100.)
```

Accuracy
========

Finally I created a dataset with the predicted and actual locations of the users
and generated 50 filtered dataset based on maximum distance between the predicted and actual 
locations. With this method I acquired some kind of accuracy metric:

```python
plt.plot(np.linspace(1, max_dist, max_dist // 2), accuracy, 'bo--')
plt.grid(True)
plt.xlabel("Distance [km]")
plt.ylabel("Accuracy [%]")
plt.savefig("accuracy-distance.png", dpi=100)
plt.show()
```


![png](/assets/images/20190107/output_7_0.png)



```python
accuracy = []
max_dist = 1 # km

for distance in np.linspace(0.01, max_dist, max_dist * 20):
    filtered_data = data.loc[data['dist'] < distance]
    accuracy.append(filtered_data.shape[0]/data.shape[0] * 100.)
    
plt.plot(np.linspace(0.1, max_dist, max_dist * 20), accuracy, 'bo--')
plt.grid(True)
plt.xlabel("Distance [km]")
plt.ylabel("Accuracy [%]")
plt.savefig("accuracy-distance.png", dpi=100)
plt.show()
```

![png](/assets/images/20190107/output_8_0.png)

Considerations
==============

There is no point in raising the maximum distance more therefore I am
not calculating the accuracy in that case. The accuracy was simply acquired by
taking the maximum number of predicted points and dividing by it on the filtered points.
Unfortunately the distance calculation in this period was not based on the Haversine metric but
on basic cartesian distance, although, it is not completely inaccurate in this 0 - 100 km scale.

Most probably the prediction accuracy would be much better in a city densely populated by tweets such as London or New York.

Visualization
=============

With some static data files, I build an Angular 6 application and deployed it on Heroku. I used Leaflet.js' Angular implementation by Assymetrix to visualize the location of users and their predicted locations. The max distance can be set with a slider but the loading time is pretty bad on maximum distance change.

Click the image below to be redirected to the application. Heroku loads very slow on the first time so be patient.

[![png](/assets/images/20190107/twitter3.png)](https://twitter-localization.herokuapp.com/)

## @Regards, Alex