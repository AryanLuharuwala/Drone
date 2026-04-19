With this repository we aim to do a complete drone control system, the data pipeline to utilize the drone data that comes from either single drones or whole swarms, and this is to be scalable to ingress
the data into the datastore, find out the intelligence, perform operations based on the required use cases, all the ingresses are from cameras or lidar so it is all point cloud data,
colmap is the research grade photogammetry processing software, it operates slow but surely, the kernels have a long way to be more optimized, the present state also does a lot of changes on top of the 
existing open source colmap and more scope for improvements exist in the places where the gpu is triggered for processing, the gpu memeory is also left unused so prospect of higher batching, a better pipeline 
the vectors that are used are research grade and are removed and reinitialized at every image run which takes a lot of processing time, claude has once implemented static arrays instead of vectors

the point cloud generation is done using either global matching but we can do iterative matching which tries to find the relations between each 2 sequential images, That is a better way to do this since
it allows for real time decoding of the point cloud presence, we need one more (RAG) pipeline where we could encode the point cloud and get an embeddings from it, it could act like a vector embedding to 
search for the position of the drone in a known spatial domain, allowing for GPS denied navigation, We also have the ability to maneuver according to magnetometer readings for detection of earth fields,
these have been shown to be used in some systems, teh photogammetry is used in cruise missiles, (didnt know that but apparently we are using cruise missile tracking), We have a terrain map of the way already
and then we use the retreival to find the location of the missile based on its relative position to the other landmarks, then we can correct course

    /---------\
  /            \
/                \
--------------------
\       missile    /
  \     0000> /^  /
    \ ---------/

We know the terrain and the navigation system detects the trajectory to be off by a few meters near a known landmark,
we traverse in the other way to get onto the right path.

Using an FPGA to do sequential mapping can help since it makes it hardware encoded but not software which is GPU dependent.

We use openMVS that does the gaussian splatting to generate the Mesh that can be exported to other places and used, we also find the volume estimation using the mesh itself
these meshes can be imported into different softwares like RS3, where we can do FoS ( Factor of Safety ) estimation.

All of the data is to be loaded onto a topomap the map version of which is the OpenStreetMap, but we cant use the OSM just as is, it doesnt encode the 3D structures, we can use drone data to encode the presence of 
buildings and 3d Data right into the database that exists, we can implement drone navigation using 3D range finding and sending the instructions to the drone, these have to be implemeted as a seperate process for each drone
to ensure with onboard processing we dont loose the drone due to loss of connectivity


we integrate the qgroundcontrol with the machine learning drone navigation system, that expands on the 3d map, then we will put in the targeting and radar

More ideas and prompts to be written here
